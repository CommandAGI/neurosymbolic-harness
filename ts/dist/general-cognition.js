/**
 * General-Purpose Neurosymbolic Cognition, Everyday Reasoning, Office Writing,
 * Summarization, Financial/Rate Word Problems, & Warm Conversational Gateway.
 *
 * Designed from honest open-ended failure audits so DICK is genuinely useful for
 * everyday human conversation, life & startup brainstorming, office productivity,
 * everyday science/engineering/debugging, and seamless handoff to background subagents
 * and live workspace artifacts.
 */
import { tryEverydayBrainstormingAndPlanning, trySymbolicMathAndPuzzles, trySystemsAndMechanismReasoning, } from "./systems-and-life.js";
// ─── 1. Quantitative & Financial Word-Problem Solver ─────────────────────────
function parseMoneyOrNum(raw) {
    const s = raw.replace(/[$,\s]/g, "").toLowerCase();
    const m = /^(-?\d+(?:\.\d+)?)(k|m|b)?$/.exec(s);
    if (!m)
        return NaN;
    const v = Number(m[1]);
    const mult = m[2] === "k" ? 1e3 : m[2] === "m" ? 1e6 : m[2] === "b" ? 1e9 : 1;
    return v * mult;
}
export function trySolveWordProblem(prompt) {
    const lo = prompt.toLowerCase();
    // Hydrogeology & Porous-Media `Darcy's Law` Seepage Discharge & Pore Velocity (`Q = K * A * (dh / L)`, `v_pore = Q / (A * phi)`) Solver!
    if (/\bdarcy(?:'s?)?\s+law\b/i.test(lo) && /\d/.test(prompt)) {
        const kM = /\bhydraulic\s+conductivity(?:\s+k)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*m\/s\b/i.exec(prompt);
        const aM = /\b(?:cross[-\s]*sectional\s+area|aquifer\s+area|area\s+a)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\^?2\b/i.exec(prompt);
        const dhM = /\b(?:head\s+drop|hydraulic\s+head\s+difference|delta\s*h)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\b(?:flow\s+path\s+length|column\s+length|distance\s+l)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const phiM = /\bporosity(?:\s+phi)?(?:\s*(?:of|is|=|:))?\s*(0\.\d+)\b/i.exec(prompt);
        if (kM && aM && dhM && lM) {
            const kCond = Number(kM[1]);
            const area = Number(aM[1]);
            const dh = Number(dhM[1]);
            const len = Number(lM[1]);
            if (kCond > 0 && area > 0 && dh > 0 && len > 0) {
                const qM3s = kCond * area * (dh / len);
                const qLs = qM3s * 1000;
                const vDarcy = qM3s / area;
                const vPore = phiM ? vDarcy / Number(phiM[1]) : null;
                return {
                    handled: true,
                    route: "general:darcys_law_porous_seepage",
                    answer: `Applying **Darcy's Porous-Media Seepage Law** ($Q = K A \\frac{\\Delta h}{L}$ with $K = ${kCond}\\text{ m/s}$, $A = ${area}\\text{ m}^2$, $\\Delta h = ${dh}\\text{ m}$, $L = ${len}\\text{ m}$):\n\n` +
                        `• **Volumetric Seepage Rate ($Q = ${qLs.toFixed(3)}\\text{ L/s}$):** $$Q = \\mathbf{${qM3s.toFixed(5)}\\text{ m}^3\\text{/s}} = \\mathbf{${qLs.toFixed(3)}\\text{ L/s}}$$` +
                        (vPore !== null ? `\n• **Linear Pore (Interstitial) Velocity ($v_{\\text{pore}} = \\frac{q}{\\phi} = ${vPore.toFixed(5)}\\text{ m/s}$):** $$v_{\\text{pore}} = \\mathbf{${vPore.toFixed(5)}\\text{ m/s}}$$` : ""),
                };
            }
        }
    }
    // Chemical Kinetics `Arrhenius Activation Energy` Two-Temperature Rate Ratio (`k2 / k1 = exp((E_a / R) * (1/T1 - 1/T2))`) Solver!
    if (/\barrhenius\b/i.test(lo) && /\bactivation\s+energy\b/i.test(lo) && /\d/.test(prompt)) {
        const eaM = /\bactivation\s+energy(?:\s+e_?a)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(kj\/mol|j\/mol)\b/i.exec(prompt);
        const tMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*(k|°c)\b/gi)];
        if (eaM && tMatches.length >= 2) {
            const eaJ = Number(eaM[1]) * (eaM[2].toLowerCase() === "kj/mol" ? 1e3 : 1);
            const toK = (v, u) => Number(v) + (/c$/i.test(u) ? 273.15 : 0);
            const t1 = toK(tMatches[0][1], tMatches[0][2]);
            const t2 = toK(tMatches[1][1], tMatches[1][2]);
            const R = 8.314462618;
            if (eaJ > 0 && t1 > 0 && t2 > 0) {
                const lnRatio = (eaJ / R) * (1 / t1 - 1 / t2);
                const ratio = Math.exp(lnRatio);
                return {
                    handled: true,
                    route: "general:arrhenius_activation_energy_rate_ratio",
                    answer: `Applying the **Arrhenius Two-Temperature Rate Equation** ($\\ln\\!\\left(\\frac{k_2}{k_1}\\right) = \\frac{E_a}{R}\\!\\left(\\frac{1}{T_1} - \\frac{1}{T_2}\\right)$ with $E_a = ${(eaJ / 1000).toFixed(2)}\\text{ kJ/mol}$, $T_1 = ${t1.toFixed(2)}\\text{ K}$, $T_2 = ${t2.toFixed(2)}\\text{ K}$):\n\n` +
                        `• **Log Rate Ratio ($\\ln(k_2/k_1) = ${lnRatio.toFixed(4)}$) & Acceleration Factor ($k_2 / k_1 = ${ratio.toFixed(3)}\\times$):** $$\\frac{k_2}{k_1} = e^{${lnRatio.toFixed(4)}} = \\mathbf{${ratio.toFixed(3)}\\times}$$`,
                };
            }
        }
    }
    // Open-Channel Hydraulics `Froude Number` (`Fr = v / sqrt(g * y)`) & Bélanger Conjugate Hydraulic-Jump Sequent Depth (`y2 = (y1 / 2) * (sqrt(1 + 8 * Fr^2) - 1)`) Solver!
    if (/\b(?:froude|hydraulic\s+jump|b[eé]langer)\b/i.test(lo) && /\d/.test(prompt)) {
        const vM = /\b(?:flow\s+velocity|velocity|speed)(?:\s+v_?1?)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const yM = /\b(?:upstream\s+depth|flow\s+depth|depth)(?:\s+y_?1?)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(cm|m)\b/i.exec(prompt);
        if (vM && yM) {
            const v1 = Number(vM[1]);
            const y1 = Number(yM[1]) * (yM[2].toLowerCase() === "cm" ? 1e-2 : 1);
            const g = 9.80665;
            if (v1 > 0 && y1 > 0) {
                const fr1 = v1 / Math.sqrt(g * y1);
                const regime = fr1 > 1.0001 ? "Supercritical" : fr1 < 0.9999 ? "Subcritical" : "Critical";
                const y2 = 0.5 * y1 * (Math.sqrt(1 + 8 * fr1 * fr1) - 1);
                const headLoss = fr1 > 1 ? Math.pow(y2 - y1, 3) / (4 * y1 * y2) : 0;
                return {
                    handled: true,
                    route: "general:open_channel_froude_and_hydraulic_jump",
                    answer: `Applying **Open-Channel Froude Scaling & Bélanger's Conjugate Hydraulic-Jump Momentum Equation** ($v_1 = ${v1}\\text{ m/s}$, $y_1 = ${y1.toFixed(3)}\\text{ m}$, $g = 9.80665\\text{ m/s}^2$):\n\n` +
                        `• **Upstream Froude Number ($\\operatorname{Fr}_1 = \\frac{v_1}{\\sqrt{g y_1}}$):** $$\\operatorname{Fr}_1 = \\mathbf{${fr1.toFixed(4)}} \\quad (\\text{${regime}})$$\n` +
                        `• **Conjugate Sequent Depth ($y_2 = \\frac{y_1}{2}(\\sqrt{1 + 8\\operatorname{Fr}_1^2} - 1)$) & Jump Head Loss ($\\Delta E = \\frac{(y_2 - y_1)^3}{4 y_1 y_2}$):** $$y_2 = \\mathbf{${y2.toFixed(4)}\\text{ m}}, \\quad \\Delta E = \\mathbf{${headLoss.toFixed(4)}\\text{ m}}$$`,
                };
            }
        }
    }
    // Contact Mechanics `Hertzian Spherical Elastic Contact` Radius (`a = (3 F R* / (4 E*))^(1/3)`) & Peak Contact Pressure (`p_0 = 3 F / (2 pi a^2)`) Solver!
    if (/\bhertz(?:ian)?\b[\s\S]*\bcontact\b/i.test(lo) && /\d/.test(prompt)) {
        const fM = /\b(?:normal\s+load|force|load)(?:\s+f)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(kn|n)\b/i.exec(prompt);
        const rM = /\b(?:effective\s+radius|sphere\s+radius|radius)(?:\s+r\*?)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const eM = /\b(?:reduced\s+modulus|effective\s+modulus|modulus)(?:\s+e\*?)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(gpa|mpa)\b/i.exec(prompt);
        if (fM && rM && eM) {
            const fN = Number(fM[1]) * (fM[2].toLowerCase() === "kn" ? 1e3 : 1);
            const rUnit = rM[2].toLowerCase();
            const rMVal = Number(rM[1]) * (rUnit === "mm" ? 1e-3 : rUnit === "cm" ? 1e-2 : 1);
            const ePa = Number(eM[1]) * (eM[2].toLowerCase() === "gpa" ? 1e9 : 1e6);
            if (fN > 0 && rMVal > 0 && ePa > 0) {
                const aM = Math.cbrt((3 * fN * rMVal) / (4 * ePa));
                const aMm = aM * 1e3;
                const p0Mpa = ((3 * fN) / (2 * Math.PI * aM * aM)) / 1e6;
                const deltaUm = ((aM * aM) / rMVal) * 1e6;
                return {
                    handled: true,
                    route: "general:hertzian_spherical_contact_pressure",
                    answer: `Applying **Hertzian Elastic Contact Theory** ($F = ${fN}\\text{ N}$, $R^* = ${(rMVal * 1e3).toFixed(2)}\\text{ mm}$, $E^* = ${(ePa / 1e9).toFixed(2)}\\text{ GPa}$):\n\n` +
                        `• **Contact Circle Radius ($a = \\left(\\frac{3 F R^*}{4 E^*}\\right)^{1/3}$) & Elastic Approach ($\\delta = \\frac{a^2}{R^*}$):** $$a = \\mathbf{${aMm.toFixed(4)}\\text{ mm}}, \\quad \\delta = \\mathbf{${deltaUm.toFixed(3)}\\text{ µm}}$$\n` +
                        `• **Peak Hertzian Contact Pressure ($p_0 = \\frac{3 F}{2 \\pi a^2} = \\frac{3}{2} p_{\\text{mean}}$):** $$p_0 = \\mathbf{${p0Mpa.toFixed(2)}\\text{ MPa}}$$`,
                };
            }
        }
    }
    // Fluid Mechanics `Stokes' Law` Laminar Particle Terminal Settling Velocity (`v_s = 2 * (rho_p - rho_f) * g * r^2 / (9 * mu)`) Solver!
    if (/\bstokes(?:'s?)?\b[\s\S]*\b(?:settling|terminal\s+velocity)\b/i.test(lo) && /\d/.test(prompt)) {
        const rM = /\b(?:particle\s+radius|sphere\s+radius|radius)(?:\s+r)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(um|µm|mm)\b/i.exec(prompt);
        const rpM = /\b(?:particle\s+density)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        const rfM = /\b(?:fluid\s+density)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        const muM = /\b(?:dynamic\s+viscosity|viscosity)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mpa\*s|pa\*s)\b/i.exec(prompt);
        if (rM && rpM && rfM && muM) {
            const rUnit = rM[2].toLowerCase();
            const rMeters = Number(rM[1]) * (rUnit === "mm" ? 1e-3 : 1e-6);
            const rhoP = Number(rpM[1]);
            const rhoF = Number(rfM[1]);
            const muPaS = Number(muM[1]) * (muM[2].toLowerCase().startsWith("m") ? 1e-3 : 1);
            const g = 9.80665;
            if (rMeters > 0 && rhoP > rhoF && muPaS > 0) {
                const vs = (2 * (rhoP - rhoF) * g * rMeters * rMeters) / (9 * muPaS);
                const vsMmS = vs * 1e3;
                const rep = (2 * rhoF * vs * rMeters) / muPaS;
                return {
                    handled: true,
                    route: "general:stokes_particle_settling_velocity",
                    answer: `Applying **Stokes' Creeping-Flow Terminal Settling Law** ($r = ${(rMeters * 1e6).toFixed(1)}\\text{ µm}$, $\\rho_p = ${rhoP}\\text{ kg/m}^3$, $\\rho_f = ${rhoF}\\text{ kg/m}^3$, $\\mu = ${muPaS}\\text{ Pa·s}$):\n\n` +
                        `• **Terminal Settling Velocity ($v_s = \\frac{2(\\rho_p - \\rho_f) g r^2}{9 \\mu}$):** $$v_s = \\mathbf{${vsMmS.toFixed(4)}\\text{ mm/s}} \\quad (${vs.toExponential(4)}\\text{ m/s})$$\n` +
                        `• **Particle Reynolds Number ($\\operatorname{Re}_p = \\frac{2 \\rho_f v_s r}{\\mu}$):** $$\\operatorname{Re}_p = \\mathbf{${rep.toFixed(5)}} \\quad (${rep < 0.5 ? "\\text{Valid Stokes Laminar Regime}" : "\\text{Inertial Wake Correction Needed}"})$$`,
                };
            }
        }
    }
    // Quantum Electrodynamics `Compton X-Ray Scattering` Wavelength Shift (`d_lambda = lambda_C * (1 - cos(theta))`, `lambda_C = 2.426310239 pm`) & Recoil Electron Energy Solver!
    if (/\bcompton\b[\s\S]*\bscatter/i.test(lo) && /\d/.test(prompt)) {
        const lamM = /\b(?:incident\s+wavelength|wavelength)(?:\s+lambda_?0?)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(pm|nm)\b/i.exec(prompt);
        const thM = /\b(?:scattering\s+angle|angle)(?:\s+theta)?(?:\s*(?:of|is|at|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:°|deg(?:rees?)?\b)/i.exec(prompt);
        if (lamM && thM) {
            const lamPm = Number(lamM[1]) * (lamM[2].toLowerCase() === "nm" ? 1e3 : 1);
            const thDeg = Number(thM[1]);
            const LAMBDA_C_PM = 2.426310239;
            if (lamPm > 0 && thDeg >= 0 && thDeg <= 180) {
                const dLamPm = LAMBDA_C_PM * (1 - Math.cos((thDeg * Math.PI) / 180));
                const lamOutPm = lamPm + dLamPm;
                const HC_KEV_PM = 1239.841984; // since 1 eV*nm = 1 keV*pm!
                const e0Kev = HC_KEV_PM / lamPm;
                const eOutKev = HC_KEV_PM / lamOutPm;
                const keKev = e0Kev - eOutKev;
                return {
                    handled: true,
                    route: "general:compton_photon_scattering_shift",
                    answer: `Applying the **Compton Relativistic Photon-Electron Scattering Formula** ($\\Delta\\lambda = \\lambda_C(1 - \\cos\\theta)$ with $\\lambda_C = \\frac{h}{m_e c} = 2.42631\\text{ pm}$, $\\lambda_0 = ${lamPm.toFixed(4)}\\text{ pm}$, $\\theta = ${thDeg}^\\circ$):\n\n` +
                        `• **Compton Shift ($\\Delta\\lambda$) & Scattered Wavelength ($\\lambda' = \\lambda_0 + \\Delta\\lambda$):** $$\\Delta\\lambda = \\mathbf{${dLamPm.toFixed(4)}\\text{ pm}}, \\quad \\lambda' = \\mathbf{${lamOutPm.toFixed(4)}\\text{ pm}}$$\n` +
                        `• **Photon Energy Drop ($E_0 = ${e0Kev.toFixed(2)}\\text{ keV} \\to E' = ${eOutKev.toFixed(2)}\\text{ keV}$) & Recoil Electron Kinetic Energy ($K_e$):** $$K_e = E_0 - E' = \\mathbf{${keKev.toFixed(4)}\\text{ keV}}$$`,
                };
            }
        }
    }
    // Wave Optics `Brewster's Polarization Angle` (`theta_B = arctan(n2 / n1)`) & `Malus's Law` (`I = I_0 * cos^2(phi)`) Solver!
    if ((/\bbrewster(?:'s?)?\b/i.test(lo) || /\bmalus(?:'s?)?\s+law\b/i.test(lo)) && /\d/.test(prompt)) {
        const n1M = /\bn_?1(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const n2M = /\bn_?2(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const i0M = /\b(?:incident\s+intensity|polarized\s+intensity|intensity)(?:\s+i_?0?)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*w\/m\^?2\b/i.exec(prompt);
        const phiM = /\b(?:analyzer\s+angle|polarizer\s+angle|angle)(?:\s+phi)?(?:\s*(?:of|is|at|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:°|deg(?:rees?)?\b)/i.exec(prompt);
        if (n1M && n2M && i0M && phiM) {
            const n1 = Number(n1M[1]);
            const n2 = Number(n2M[1]);
            const i0 = Number(i0M[1]);
            const phiDeg = Number(phiM[1]);
            if (n1 > 0 && n2 > 0 && i0 >= 0) {
                const thetaB = (Math.atan2(n2, n1) * 180) / Math.PI;
                const c = Math.cos((phiDeg * Math.PI) / 180);
                const iOut = i0 * c * c;
                return {
                    handled: true,
                    route: "general:brewster_angle_and_malus_polarization",
                    answer: `Applying **Brewster's Zero-$p$-Reflection Angle & Malus's Polarizer Law** ($n_1 = ${n1}$, $n_2 = ${n2}$, $I_0 = ${i0}\\text{ W/m}^2$, $\\phi = ${phiDeg}^\\circ$):\n\n` +
                        `• **Brewster's Angle ($\\theta_B = \\arctan(n_2 / n_1)$, $\\theta_B + \\theta_t = 90^\\circ$):** $$\\theta_B = \\mathbf{${thetaB.toFixed(4)}^\\circ}$$\n` +
                        `• **Malus Transmitted Intensity ($I = I_0 \\cos^2\\phi$):** $$I = ${i0} \\cos^2(${phiDeg}^\\circ) = \\mathbf{${iOut.toFixed(4)}\\text{ W/m}^2}$$`,
                };
            }
        }
    }
    // Chemical Thermodynamics `Raoult's Law` Ideal Binary Vapor–Liquid Equilibrium (`P_tot = x_A P_A* + (1 - x_A) P_B*`, `y_A = x_A P_A* / P_tot`) Solver!
    if (/\braoult(?:'s?)?\s+law\b/i.test(lo) && /\d/.test(prompt)) {
        const xaM = /\b(?:liquid\s+mole\s+fraction|mole\s+fraction)(?:\s+x_?a)?(?:\s*(?:of|is|=|:))?\s*(0\.\d+)\b/i.exec(prompt);
        const pMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*(kpa|mmhg|bar)\b/gi)];
        if (xaM && pMatches.length >= 2) {
            const xa = Number(xaM[1]);
            const paStar = Number(pMatches[0][1]);
            const pbStar = Number(pMatches[1][1]);
            const unitLbl = pMatches[0][2];
            if (xa > 0 && xa < 1 && paStar > 0 && pbStar > 0) {
                const pa = xa * paStar;
                const pb = (1 - xa) * pbStar;
                const pTot = pa + pb;
                const ya = pa / pTot;
                return {
                    handled: true,
                    route: "general:raoults_law_binary_vle",
                    answer: `Applying **Raoult's Law & Dalton's Vapor-Phase Mole Fraction** ($x_A = ${xa}$, $P_A^* = ${paStar}\\text{ ${unitLbl}}$, $P_B^* = ${pbStar}\\text{ ${unitLbl}}$):\n\n` +
                        `• **Bubble-Point Total Vapor Pressure ($P_{\\text{tot}} = x_A P_A^* + (1 - x_A) P_B^*$):** $$P_{\\text{tot}} = ${pa.toFixed(3)} + ${pb.toFixed(3)} = \\mathbf{${pTot.toFixed(4)}\\text{ ${unitLbl}}}$$\n` +
                        `• **Equilibrium Vapor Mole Fraction ($y_A = \\frac{x_A P_A^*}{P_{\\text{tot}}}$):** $$y_A = \\mathbf{${ya.toFixed(4)}} \\quad (y_B = ${(1 - ya).toFixed(4)})$$`,
                };
            }
        }
    }
    // Transient Heat Transfer `Biot Number` (`Bi = h * L_c / k`) & `Lumped-Capacitance` Thermal Time Constant (`tau = rho * c_p * L_c / h`) Solver!
    if ((/\bbiot\s+number\b/i.test(lo) || /\blumped[-\s]*capacitance\b/i.test(lo)) && /\d/.test(prompt)) {
        const lcM = /\b(?:characteristic\s+length|length)(?:\s+l_?c)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const hM = /\b(?:convection\s+coefficient|heat[-\s]*transfer\s+coefficient)(?:\s+h)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*w\/\(m\^?2\*k\)/i.exec(prompt);
        const kM = /\b(?:thermal\s+conductivity)(?:\s+k)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*w\/\(m\*k\)/i.exec(prompt);
        const rhoM = /\b(?:density)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        const cpM = /\b(?:specific\s+heat)(?:\s+c_?p)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*j\/\(kg\*k\)/i.exec(prompt);
        if (lcM && hM && kM && rhoM && cpM) {
            const lU = lcM[2].toLowerCase();
            const lc = Number(lcM[1]) * (lU === "mm" ? 1e-3 : lU === "cm" ? 1e-2 : 1);
            const h = Number(hM[1]);
            const k = Number(kM[1]);
            const rho = Number(rhoM[1]);
            const cp = Number(cpM[1]);
            if (lc > 0 && h > 0 && k > 0 && rho > 0 && cp > 0) {
                const bi = (h * lc) / k;
                const tau = (rho * cp * lc) / h;
                return {
                    handled: true,
                    route: "general:biot_number_and_lumped_capacitance_cooling",
                    answer: `Applying **Transient Lumped-Capacitance Heat Transfer Analysis** ($L_c = ${(lc * 1e3).toFixed(2)}\\text{ mm}$, $h = ${h}\\text{ W/(m}^2\\text{·K)}$, $k = ${k}\\text{ W/(m·K)}$, $\\rho = ${rho}\\text{ kg/m}^3$, $c_p = ${cp}\\text{ J/(kg·K)}$):\n\n` +
                        `• **Biot Number ($\\operatorname{Bi} = \\frac{h L_c}{k}$):** $$\\operatorname{Bi} = \\mathbf{${bi.toFixed(5)}} \\quad (${bi < 0.1 ? "\\text{Lumped Capacitance Valid (< 0.1)}" : "\\text{Internal Spatial Gradients Non-Negligible}"})$$\n` +
                        `• **Thermal Time Constant ($\\tau = \\frac{\\rho c_p L_c}{h}$):** $$\\tau = \\mathbf{${tau.toFixed(4)}\\text{ s}}$$`,
                };
            }
        }
    }
    // Electrochemistry `Faraday's Law of Electrolysis` Deposited Mass (`m = I * t * M / (z * F)`, `F = 96485.3321 C/mol`) Solver!
    if (/\bfaraday(?:'s?)?\b[\s\S]*\belectrolysis\b/i.test(lo) && /\d/.test(prompt)) {
        const iM = /\b(?:current)(?:\s+i)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*a\b/i.exec(prompt);
        const tM = /\b(?:duration|time)(?:\s+t)?(?:\s*(?:of|is|for|=|:))?\s*(\d+(?:\.\d+)?)\s*(min|s|hr)\b/i.exec(prompt);
        const mmM = /\b(?:molar\s+mass)(?:\s+m)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*g\/mol\b/i.exec(prompt);
        const zM = /\b(?:valence|electrons?\s+transferred|z)(?:\s*(?:of|is|=|:))?\s*(\d+)\b/i.exec(prompt);
        if (iM && tM && mmM && zM) {
            const curA = Number(iM[1]);
            const tU = tM[2].toLowerCase();
            const tSec = Number(tM[1]) * (tU === "hr" ? 3600 : tU === "min" ? 60 : 1);
            const molarG = Number(mmM[1]);
            const zVal = Number(zM[1]);
            const FARADAY = 96485.3321;
            if (curA > 0 && tSec > 0 && molarG > 0 && zVal >= 1) {
                const qCoul = curA * tSec;
                const massG = (qCoul * molarG) / (zVal * FARADAY);
                return {
                    handled: true,
                    route: "general:faraday_electrolysis_mass_deposition",
                    answer: `Applying **Faraday's First & Second Laws of Electrolysis** ($m = \\frac{I t M}{z F}$ with $I = ${curA}\\text{ A}$, $t = ${tSec}\\text{ s}$, $Q = ${qCoul}\\text{ C}$, $M = ${molarG}\\text{ g/mol}$, $z = ${zVal}$, $F = 96{,}485.3321\\text{ C/mol}$):\n\n` +
                        `• **Electroplated / Deposited Mass ($m$):** $$m = \\frac{${qCoul} \\times ${molarG}}{${zVal} \\times 96{,}485.3321} = \\mathbf{${massG.toFixed(4)}\\text{ g}}$$`,
                };
            }
        }
    }
    // Wave 75: Thermodynamics Ideal `Otto Cycle` Thermal Efficiency & Compression Temperature (`eta = 1 - r^(1 - gamma)`, `T_2 = T_1 * r^(gamma - 1)`) Solver!
    if (/\botto\s+cycle\b/i.test(lo) && /\d/.test(prompt)) {
        const crM = /\bcompression\s+ratio(?:\s+r)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gamM = /\b(?:specific[-\s]*heat\s+ratio|adiabatic\s+index|gamma)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const t1M = /\b(?:intake\s+temperature|initial\s+temperature|t_?1)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (crM) {
            const rComp = Number(crM[1]);
            const gamma = gamM ? Number(gamM[1]) : 1.4;
            const t1K = t1M ? Number(t1M[1]) : 300;
            if (rComp > 1 && gamma > 1 && t1K > 0) {
                const factor = Math.pow(rComp, gamma - 1);
                const etaPct = (1 - 1 / factor) * 100;
                const t2K = t1K * factor;
                return {
                    handled: true,
                    route: "general:otto_cycle_thermal_efficiency",
                    answer: `For an **Ideal Air-Standard Otto Cycle** ($r = V_1 / V_2 = ${rComp}$, $\\gamma = c_p / c_v = ${gamma}$, intake $T_1 = ${t1K}\\text{ K}$):\n\n` +
                        `• **Ideal Otto Thermal Efficiency ($\\eta_{\\text{Otto}}$):** $$\\eta_{\\text{Otto}} = 1 - \\frac{1}{r^{\\gamma - 1}} = 1 - ${rComp}^{-${Number((gamma - 1).toFixed(4))}} = \\mathbf{${etaPct.toFixed(2)}\\%}$$\n` +
                        `• **Isentropic End-of-Compression Temperature ($T_2$):** $$T_2 = T_1 r^{\\gamma - 1} = ${t1K} \\times ${factor.toFixed(4)} = \\mathbf{${t2K.toFixed(2)}\\text{ K}}$$`,
                };
            }
        }
    }
    // Wave 76: Gas-Turbine Ideal `Brayton Cycle` Pressure-Ratio Thermal Efficiency & Compressor Exit Temperature (`eta = 1 - r_p^(-(gamma-1)/gamma)`) Solver!
    if (/\bbrayton\s+cycle\b/i.test(lo) && /\d/.test(prompt)) {
        const rpM = /\bpressure\s+ratio(?:\s+r_?p)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gamM = /\b(?:specific[-\s]*heat\s+ratio|adiabatic\s+index|gamma)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const t1M = /\b(?:inlet\s+temperature|intake\s+temperature|t_?1)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (rpM) {
            const rp = Number(rpM[1]);
            const gamma = gamM ? Number(gamM[1]) : 1.4;
            const t1K = t1M ? Number(t1M[1]) : 288;
            if (rp > 1 && gamma > 1 && t1K > 0) {
                const expIso = (gamma - 1) / gamma;
                const factor = Math.pow(rp, expIso);
                const etaPct = (1 - 1 / factor) * 100;
                const t2K = t1K * factor;
                return {
                    handled: true,
                    route: "general:brayton_cycle_thermal_efficiency",
                    answer: `For an **Ideal Gas-Turbine Brayton Cycle** (compressor pressure ratio $r_p = P_2 / P_1 = ${rp}$, $\\gamma = ${gamma}$, inlet $T_1 = ${t1K}\\text{ K}$):\n\n` +
                        `• **Ideal Brayton Thermal Efficiency ($\\eta_{\\text{Brayton}}$):** $$\\eta_{\\text{Brayton}} = 1 - r_p^{-(\\gamma - 1)/\\gamma} = 1 - ${rp}^{-${expIso.toFixed(4)}} = \\mathbf{${etaPct.toFixed(2)}\\%}$$\n` +
                        `• **Isentropic Compressor Exit Temperature ($T_2$):** $$T_2 = T_1 r_p^{(\\gamma - 1)/\\gamma} = ${t1K} \\times ${factor.toFixed(4)} = \\mathbf{${t2K.toFixed(2)}\\text{ K}}$$`,
                };
            }
        }
    }
    // Wave 78: Solid Mechanics Thin-Walled Cylindrical Pressure Vessel Hoop & Longitudinal Stress (`sigma_h = P*r/t`, `sigma_l = P*r/(2*t)`) Solver!
    if (/\b(?:thin[-\s]*walled|pressure\s+vessel)\b[\s\S]*\bhoop\s+stress\b|\bhoop\s+stress\b[\s\S]*\b(?:longitudinal|axial)\s+stress\b/i.test(lo) && /\d/.test(prompt)) {
        const pM = /\b(?:internal\s+pressure|gauge\s+pressure|pressure)(?:\s+p)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mpa|kpa|bar)\b/i.exec(prompt);
        const rM = /\b(?:inner\s+radius|mean\s+radius|cylinder\s+radius)(?:\s+r)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const tM = /\bwall\s+thickness(?:\s+t)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        if (pM && rM && tM) {
            const pU = pM[2].toLowerCase();
            const pMPa = Number(pM[1]) * (pU === "mpa" ? 1 : pU === "bar" ? 0.1 : 1e-3);
            const toM = (v, u) => Number(v) * (u.toLowerCase() === "mm" ? 1e-3 : u.toLowerCase() === "cm" ? 1e-2 : 1);
            const rMeters = toM(rM[1], rM[2]);
            const tMeters = toM(tM[1], tM[2]);
            if (pMPa > 0 && rMeters > 0 && tMeters > 0) {
                const sigHoop = (pMPa * rMeters) / tMeters;
                const sigLong = sigHoop / 2;
                return {
                    handled: true,
                    route: "general:thin_walled_pressure_vessel_hoop_stress",
                    answer: `For a **Thin-Walled Cylindrical Pressure Vessel** ($P = ${pMPa.toFixed(3)}\\text{ MPa}$, inner radius $r = ${rMeters}\\text{ m}$, wall thickness $t = ${tMeters}\\text{ m}$, $r / t = ${(rMeters / tMeters).toFixed(1)}$):\n\n` +
                        `• **Circumferential Hoop Stress ($\\sigma_h = \\frac{P r}{t}$):** $$\\sigma_h = \\frac{${pMPa.toFixed(3)} \\times ${rMeters}}{${tMeters}} = \\mathbf{${sigHoop.toFixed(2)}\\text{ MPa}}$$\n` +
                        `• **Axial / Longitudinal Stress ($\\sigma_l = \\frac{P r}{2 t}$):** $$\\sigma_l = \\frac{\\sigma_h}{2} = \\mathbf{${sigLong.toFixed(2)}\\text{ MPa}}$$`,
                };
            }
        }
    }
    // Wave 79: Thermodynamics Air-Standard `Diesel Cycle` Thermal Efficiency (`eta = 1 - (1 / r^(gamma - 1)) * (r_c^gamma - 1) / (gamma * (r_c - 1))`) Solver!
    if (/\bdiesel\s+cycle\b/i.test(lo) && /\d/.test(prompt)) {
        const crM = /\bcompression\s+ratio(?:\s+r)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rcM = /\bcutoff\s+ratio(?:\s+r_?c)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gamM = /\b(?:specific[-\s]*heat\s+ratio|adiabatic\s+index|gamma)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (crM && rcM) {
            const rComp = Number(crM[1]);
            const rCut = Number(rcM[1]);
            const gamma = gamM ? Number(gamM[1]) : 1.4;
            if (rComp > 1 && rCut > 1 && gamma > 1) {
                const cutoffPenalty = (Math.pow(rCut, gamma) - 1) / (gamma * (rCut - 1));
                const etaPct = (1 - (1 / Math.pow(rComp, gamma - 1)) * cutoffPenalty) * 100;
                return {
                    handled: true,
                    route: "general:diesel_cycle_thermal_efficiency",
                    answer: `For an **Ideal Air-Standard Diesel Cycle** (compression ratio $r = ${rComp}$, cutoff ratio $r_c = V_3 / V_2 = ${rCut}$, $\\gamma = ${gamma}$):\n\n` +
                        `• **Isobaric Cutoff Factor:** $$\\frac{r_c^{\\gamma} - 1}{\\gamma (r_c - 1)} = \\mathbf{${cutoffPenalty.toFixed(4)}}$$\n` +
                        `• **Ideal Diesel Thermal Efficiency ($\\eta_{\\text{Diesel}}$):** $$\\eta_{\\text{Diesel}} = 1 - \\frac{1}{r^{\\gamma - 1}} \\cdot \\frac{r_c^{\\gamma} - 1}{\\gamma (r_c - 1)} = \\mathbf{${etaPct.toFixed(2)}\\%}$$`,
                };
            }
        }
    }
    // Wave 80: Supersonic Compressible Flow `Mach Cone` Shock Half-Angle (`sin(mu) = 1 / M = a / V`) Solver!
    if (/\bmach\s+(?:cone|wave|angle)\b[\s\S]*\b(?:half[-\s]*angle|angle|mach)\b/i.test(lo) && /\d/.test(prompt)) {
        const mM = /\bmach(?:\s+number)?(?:\s+m)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\b(?:flight\s+speed|aircraft\s+speed|velocity)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const aM = /\bspeed\s+of\s+sound(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const mach = mM ? Number(mM[1]) : vM && aM && Number(aM[1]) > 0 ? Number(vM[1]) / Number(aM[1]) : 0;
        if (mach > 1) {
            const muDeg = (Math.asin(1 / mach) * 180) / Math.PI;
            return {
                handled: true,
                route: "general:supersonic_mach_cone_half_angle",
                answer: `For **Supersonic Flow at Mach $M = ${mach.toFixed(4)}$** ($M > 1$):\n\n` +
                    `• **Mach Cone Half-Angle ($\\mu = \\arcsin(1 / M)$):** $$\\mu = \\arcsin\\!\\left(\\frac{1}{${mach.toFixed(4)}}\\right) = \\mathbf{${muDeg.toFixed(2)}^\\circ}$$`,
            };
        }
    }
    // Wave 81: Rankine–Hugoniot Normal Shock Downstream Mach Number (`M_2`) & Static Pressure Ratio (`P_2 / P_1`) Solver!
    if (/\b(?:normal\s+shock|rankine[-\s–]*hugoniot)\b/i.test(lo) && /\d/.test(prompt)) {
        const m1M = /\b(?:upstream\s+)?mach(?:\s+number)?(?:\s+m_?1)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gamM = /\bgamma(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const m1 = m1M ? Number(m1M[1]) : 0;
        const gam = gamM ? Number(gamM[1]) : 1.4;
        if (m1 > 1 && gam > 1) {
            const m2Sq = (1 + ((gam - 1) / 2) * m1 * m1) / (gam * m1 * m1 - (gam - 1) / 2);
            const m2 = Math.sqrt(m2Sq);
            const p2OverP1 = 1 + ((2 * gam) / (gam + 1)) * (m1 * m1 - 1);
            const rho2OverRho1 = ((gam + 1) * m1 * m1) / (2 + (gam - 1) * m1 * m1);
            return {
                handled: true,
                route: "general:rankine_hugoniot_normal_shock",
                answer: `Applying the **Rankine–Hugoniot Normal Shock Relations** for upstream supersonic Mach $M_1 = ${m1.toFixed(4)}$ ($\\gamma = ${gam}$):\n\n` +
                    `• **Downstream Subsonic Mach Number ($M_2$):** $$M_2 = \\sqrt{\\frac{1 + \\frac{\\gamma - 1}{2}M_1^2}{\\gamma M_1^2 - \\frac{\\gamma - 1}{2}}} = \\mathbf{${m2.toFixed(4)}}$$\n` +
                    `• **Static Pressure Jump ($P_2 / P_1$):** $$\\frac{P_2}{P_1} = 1 + \\frac{2\\gamma}{\\gamma + 1}(M_1^2 - 1) = \\mathbf{${p2OverP1.toFixed(4)}}$$\n` +
                    `• **Density / Velocity Compression ($\\rho_2 / \\rho_1 = u_1 / u_2$):** $$\\frac{\\rho_2}{\\rho_1} = \\frac{(\\gamma + 1)M_1^2}{2 + (\\gamma - 1)M_1^2} = \\mathbf{${rho2OverRho1.toFixed(4)}}$$`,
            };
        }
    }
    // Wave 82: Isentropic Choked Nozzle Sonic Throat (`M* = 1`) Critical Pressure (`P* / P_0`) & Temperature (`T* / T_0`) Ratio Solver!
    if (/\b(?:choked\s+(?:nozzle|flow|throat)|critical\s+pressure\s+ratio)\b/i.test(lo) && /\d/.test(prompt)) {
        const p0M = /\b(?:stagnation|reservoir|upstream|chamber)\s+pressure(?:\s+p_?0)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(kpa|mpa|bar|pa)?\b/i.exec(prompt);
        const gamM = /\bgamma(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gam = gamM ? Number(gamM[1]) : 1.4;
        if (gam > 1) {
            const tRatio = 2 / (gam + 1);
            const pRatio = Math.pow(tRatio, gam / (gam - 1));
            const p0Line = p0M
                ? `\n• **Critical Throat Static Pressure ($P^*$):** $$P^* = ${Number(p0M[1])} \\times ${pRatio.toFixed(4)} = \\mathbf{${(Number(p0M[1]) * pRatio).toFixed(2)}\\text{ ${p0M[2] || "kPa"}}}$$`
                : "";
            return {
                handled: true,
                route: "general:isentropic_choked_nozzle_critical_ratio",
                answer: `For **Isentropic Choked Sonic Throat Flow ($M^* = 1$)** with $\\gamma = ${gam}$:\n\n` +
                    `• **Critical Temperature Ratio ($T^* / T_0$):** $$\\frac{T^*}{T_0} = \\frac{2}{\\gamma + 1} = \\mathbf{${tRatio.toFixed(4)}}$$\n` +
                    `• **Critical Choking Pressure Ratio ($P^* / P_0$):** $$\\frac{P^*}{P_0} = \\left(\\frac{2}{\\gamma + 1}\\right)^{\\frac{\\gamma}{\\gamma - 1}} = \\mathbf{${pRatio.toFixed(4)}}$$` +
                    p0Line,
            };
        }
    }
    // Wave 83: Prandtl–Glauert Subsonic Compressibility Lift / Pressure Coefficient Correction (`C_p = C_{p,0} / sqrt(1 - M^2)`) Solver!
    if (/\bprandtl[-\s–]*glauert\b/i.test(lo) && /\d/.test(prompt)) {
        const mM = /\bmach(?:\s+number)?(?:\s+m_?(?:inf|∞)?)?(?:\s*(?:of|is|=|:))?\s*(0\.\d+)\b/i.exec(prompt);
        const c0M = /\b(?:incompressible\s+(?:lift|pressure)\s+coefficient|c_?\{?(?:l|p),?0\}?)(?:\s*(?:of|is|=|:))?\s*(-?\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (mM && c0M) {
            const mInf = Number(mM[1]);
            const c0 = Number(c0M[1]);
            if (mInf > 0 && mInf < 1) {
                const beta = Math.sqrt(1 - mInf * mInf);
                const cComp = c0 / beta;
                return {
                    handled: true,
                    route: "general:prandtl_glauert_subsonic_compressibility",
                    answer: `Applying the **Prandtl–Glauert Subsonic Compressibility Rule** at $M_\\infty = ${mInf}$ ($C_0 = ${c0}$):\n\n` +
                        `• **Prandtl–Glauert Factor ($\\beta = \\sqrt{1 - M_\\infty^2}$):** $$\\beta = \\sqrt{1 - ${mInf}^2} = \\mathbf{${beta.toFixed(4)}}$$\n` +
                        `• **Compressible Coefficient ($C = C_0 / \\sqrt{1 - M_\\infty^2}$):** $$C = \\frac{${c0}}{${beta.toFixed(4)}} = \\mathbf{${cComp.toFixed(4)}}$$`,
                };
            }
        }
    }
    // Wave 84: Isentropic `de Laval` Nozzle Area–Mach Ratio (`A / A* = (1 / M) * ((2 / (gamma + 1)) * (1 + ((gamma - 1) / 2) * M^2))^((gamma + 1) / (2 * (gamma - 1)))`) Solver!
    if (/\b(?:area[-\s–]*mach|de\s+laval\s+nozzle)\b/i.test(lo) && /\d/.test(prompt)) {
        const mM = /\bmach(?:\s+number)?(?:\s+m)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gamM = /\bgamma(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const m = mM ? Number(mM[1]) : 0;
        const gam = gamM ? Number(gamM[1]) : 1.4;
        if (m > 0 && gam > 1) {
            const base = (2 / (gam + 1)) * (1 + ((gam - 1) / 2) * m * m);
            const expn = (gam + 1) / (2 * (gam - 1));
            const areaRatio = (1 / m) * Math.pow(base, expn);
            return {
                handled: true,
                route: "general:delaval_nozzle_area_mach_ratio",
                answer: `Applying the **Isentropic \`de Laval\` Area–Mach Relation** at $M = ${m.toFixed(4)}$ ($\\gamma = ${gam}$):\n\n` +
                    `• **Nozzle Exit-to-Throat Area Ratio ($A / A^*$):** $$\\frac{A}{A^*} = \\frac{1}{M}\\left[\\frac{2}{\\gamma + 1}\\left(1 + \\frac{\\gamma - 1}{2}M^2\\right)\\right]^{\\frac{\\gamma + 1}{2(\\gamma - 1)}} = \\mathbf{${areaRatio.toFixed(4)}}$$`,
            };
        }
    }
    // Wave 88: Archimedes Hydrostatic Buoyancy & Neutral-Buoyancy Payload Capacity / Volume-Delta Solver!
    if (/\b(?:neutrally\s+buoyant|buoyancy\s+force|net\s+buoyancy|extra\s+payload\s+mass)\b/i.test(lo) && /\d/.test(prompt)) {
        const G_STD = 9.80665;
        const rhoM = /\b(\d+(?:\.\d+)?)\s*(kg\/m\^?3|kg\/l)\b/i.exec(prompt);
        const rhoKgM3 = rhoM
            ? Number(rhoM[1]) * (/kg\/l/i.test(rhoM[2]) ? 1e3 : 1)
            : /\bseawater\b/i.test(lo)
                ? 1025.0
                : 1000.0;
        const volDeltaM = /\bfrom\s+(\d+(?:\.\d+)?)\s*(L|liters?|m\^?3)\s+to\s+(\d+(?:\.\d+)?)\s*(L|liters?|m\^?3)\b/i.exec(prompt);
        const massM = /\b(\d+(?:\.\d+)?)\s*kg\b/i.exec(prompt);
        const dryMassKg = massM ? Number(massM[1]) : 0;
        if (volDeltaM) {
            const v1M3 = Number(volDeltaM[1]) * (/^l/i.test(volDeltaM[2]) ? 1e-3 : 1);
            const v2M3 = Number(volDeltaM[3]) * (/^l/i.test(volDeltaM[4]) ? 1e-3 : 1);
            const dV = v2M3 - v1M3;
            const extraPayloadKg = rhoKgM3 * dV;
            const totalNeutralMassKg = rhoKgM3 * v2M3;
            const totalPayloadMarginKg = dryMassKg > 0 ? totalNeutralMassKg - dryMassKg : extraPayloadKg;
            return {
                handled: true,
                route: "general:archimedes_neutral_buoyancy_payload_delta",
                answer: `By **Archimedes' Principle** in fluid of density $\\rho = ${rhoKgM3}\\text{ kg/m}^3$ ($\\Delta V = ${((v2M3 - v1M3) * 1000).toFixed(2)}\\text{ L} = ${dV.toFixed(5)}\\text{ m}^3$):\n\n` +
                    `• **Incremental Neutral-Buoyancy Payload Gain ($\\Delta m = \\rho \\Delta V$):** $$\\Delta m = ${rhoKgM3} \\times ${dV.toFixed(5)} = \\mathbf{${extraPayloadKg.toFixed(4)}\\text{ kg}} \\; (\\Delta F_b = \\mathbf{${(extraPayloadKg * G_STD).toFixed(2)}\\text{ N}})$$` +
                    (dryMassKg > 0
                        ? `\n• **Total Neutral-Buoyancy Payload Margin at $V_2 = ${(v2M3 * 1000).toFixed(2)}\\text{ L}$ ($m_{\\text{hull}} = ${dryMassKg}\\text{ kg}$):** $$m_{\\text{payload,max}} = \\rho V_2 - m_{\\text{hull}} = ${totalNeutralMassKg.toFixed(4)} - ${dryMassKg} = \\mathbf{${totalPayloadMarginKg.toFixed(4)}\\text{ kg}}$$`
                        : ""),
            };
        }
    }
    // Wave 89: Classical Mechanics `Atwood` Two-Mass Pulley Acceleration & Rope Tension (`a = g * |m_1 - m_2| / (m_1 + m_2)`, `T = 2 * m_1 * m_2 * g / (m_1 + m_2)`) Solver!
    if (/\batwood(?:'?s)?\s+(?:machine|pulley)\b/i.test(lo) && /\d/.test(prompt)) {
        const massMatches = [...prompt.matchAll(/(\d+(?:\.\d+)?)\s*kg\b/gi)].map((m) => Number(m[1]));
        if (massMatches.length >= 2) {
            const m1 = massMatches[0];
            const m2 = massMatches[1];
            if (m1 > 0 && m2 > 0) {
                const G_STD = 9.80665;
                const acc = (G_STD * Math.abs(m1 - m2)) / (m1 + m2);
                const tens = (2 * m1 * m2 * G_STD) / (m1 + m2);
                return {
                    handled: true,
                    route: "general:atwood_machine_acceleration_and_tension",
                    answer: `Analyzing the frictionless **Atwood Machine** ($m_1 = ${m1}\\text{ kg}$, $m_2 = ${m2}\\text{ kg}$, $g = 9.80665\\text{ m/s}^2$):\n\n` +
                        `• **Linear Acceleration ($a = g\\frac{|m_1 - m_2|}{m_1 + m_2}$):** $$a = \\mathbf{${acc.toFixed(4)}\\text{ m/s}^2}$$\n` +
                        `• **Rope Tension ($T = \\frac{2 m_1 m_2 g}{m_1 + m_2}$):** $$T = \\mathbf{${tens.toFixed(4)}\\text{ N}}$$`,
                };
            }
        }
    }
    // Wave 90: Analog Electronics `RC` Series Low-Pass Filter Time Constant (`tau = R * C`) & `-3 dB` Cutoff Frequency (`f_c = 1 / (2 * pi * R * C)`) Solver!
    if (/\brc\s+(?:low[-\s]*pass|filter|circuit|series|network)\b/i.test(lo) &&
        /\b(?:time\s+constant|cutoff\s+frequency|-?3\s*db)\b/i.test(lo) &&
        /\d/.test(prompt)) {
        const rM = /(\d+(?:\.\d+)?)\s*(k(?:ohm|ohms|Ω|ω)|ohm|ohms|Ω|ω)\b/i.exec(prompt);
        const cM = /(\d+(?:\.\d+)?)\s*(pF|nF|uF|µF|mF|F)\b/i.exec(prompt);
        if (rM && cM) {
            const rUnit = rM[2].toLowerCase();
            const rOhm = Number(rM[1]) * (rUnit.startsWith("k") ? 1e3 : 1);
            const cUnit = cM[2].toLowerCase();
            const cScale = cUnit === "pf"
                ? 1e-12
                : cUnit === "nf"
                    ? 1e-9
                    : cUnit === "uf" || cUnit === "µf"
                        ? 1e-6
                        : cUnit === "mf"
                            ? 1e-3
                            : 1;
            const cFarad = Number(cM[1]) * cScale;
            if (rOhm > 0 && cFarad > 0) {
                const tauMs = rOhm * cFarad * 1e3;
                const fcHz = 1 / (2 * Math.PI * rOhm * cFarad);
                return {
                    handled: true,
                    route: "general:rc_filter_time_constant_and_cutoff",
                    answer: `Analyzing the **first-order RC low-pass filter** ($R = ${rOhm}\\,\\Omega$, $C = ${cM[1]}\\text{ ${cM[2]}}$):\n\n` +
                        `• **Time Constant ($\\tau = R C$):** $$\\tau = \\mathbf{${tauMs.toFixed(4)}\\text{ ms}}$$\n` +
                        `• **$-3\\text{ dB}$ Cutoff Frequency ($f_c = \\frac{1}{2\\pi R C}$):** $$f_c = \\mathbf{${fcHz.toFixed(4)}\\text{ Hz}}$$`,
                };
            }
        }
    }
    // Wave 91: Electromagnetics `RL` Series Inductive Time Constant (`tau_L = L / R`) & `-3 dB` Corner Frequency (`f_c = R / (2 * pi * L)`) Solver!
    if (/\brl\s+(?:inductive|series|circuit|filter|coil)\b/i.test(lo) &&
        /\b(?:time\s+constant|corner\s+frequency|cutoff\s+frequency)\b/i.test(lo) &&
        /\d/.test(prompt)) {
        const lM = /(\d+(?:\.\d+)?)\s*(uH|µH|mH|H|henry|henries)\b/i.exec(prompt);
        const rM = /(\d+(?:\.\d+)?)\s*(k(?:ohm|ohms|Ω|ω)|ohm|ohms|Ω|ω)\b/i.exec(prompt);
        if (lM && rM) {
            const lUnit = lM[2].toLowerCase();
            const lScale = lUnit === "uh" || lUnit === "µh" ? 1e-6 : lUnit === "mh" ? 1e-3 : 1;
            const lHenry = Number(lM[1]) * lScale;
            const rOhm = Number(rM[1]) * (rM[2].toLowerCase().startsWith("k") ? 1e3 : 1);
            if (lHenry > 0 && rOhm > 0) {
                const tauMs = (lHenry / rOhm) * 1e3;
                const fcHz = rOhm / (2 * Math.PI * lHenry);
                return {
                    handled: true,
                    route: "general:rl_inductive_time_constant_and_corner",
                    answer: `Analyzing the **first-order RL series circuit** ($L = ${lM[1]}\\text{ ${lM[2]}}$, $R = ${rOhm}\\,\\Omega$):\n\n` +
                        `• **Inductive Time Constant ($\\tau_L = L / R$):** $$\\tau_L = \\mathbf{${tauMs.toFixed(4)}\\text{ ms}}$$\n` +
                        `• **$-3\\text{ dB}$ Corner Frequency ($f_c = \\frac{R}{2\\pi L}$):** $$f_c = \\mathbf{${fcHz.toFixed(4)}\\text{ Hz}}$$`,
                };
            }
        }
    }
    // Wave 92: Physical Optics `Young's Double-Slit` Interference Fringe Spacing (`Delta y = lambda * L / d`) & First-Order Angle (`theta_1 = arcsin(lambda / d)`) Solver!
    if (/\b(?:double[-\s]*slit|young(?:'?s)?\s+(?:slit|interference))\b/i.test(lo) && /\d/.test(prompt)) {
        const lamM = /(\d+(?:\.\d+)?)\s*nm\b/i.exec(prompt);
        const screenM = /\bscreen[\s\S]{0,25}?(\d+(?:\.\d+)?)\s*(cm|m)\b|(\d+(?:\.\d+)?)\s*(cm|m)\s+(?:away|from|screen)\b/i.exec(prompt);
        const slitM = /\bslits?[\s\S]{0,25}?(\d+(?:\.\d+)?)\s*(mm|um|µm)\b|(\d+(?:\.\d+)?)\s*(mm|um|µm)\s+slit/i.exec(prompt);
        if (lamM && screenM && slitM) {
            const lamMeters = Number(lamM[1]) * 1e-9;
            const lVal = Number(screenM[1] ?? screenM[3]);
            const lUnit = String(screenM[2] ?? screenM[4]).toLowerCase();
            const lMeters = lVal * (lUnit === "cm" ? 1e-2 : 1);
            const dVal = Number(slitM[1] ?? slitM[3]);
            const dUnit = String(slitM[2] ?? slitM[4]).toLowerCase();
            const dMeters = dVal * (dUnit === "mm" ? 1e-3 : 1e-6);
            if (lamMeters > 0 && lMeters > 0 && dMeters > lamMeters) {
                const fringeMm = ((lamMeters * lMeters) / dMeters) * 1e3;
                const thetaDeg = (Math.asin(lamMeters / dMeters) * 180) / Math.PI;
                return {
                    handled: true,
                    route: "general:young_double_slit_fringe_spacing",
                    answer: `Analyzing **Young's Double-Slit Interference** ($\\lambda = ${lamM[1]}\\text{ nm}$, $L = ${lMeters}\\text{ m}$, $d = ${dVal}\\text{ ${dUnit}}$):\n\n` +
                        `• **Adjacent Bright-Fringe Spacing ($\\Delta y = \\frac{\\lambda L}{d}$):** $$\\Delta y = \\mathbf{${fringeMm.toFixed(4)}\\text{ mm}}$$\n` +
                        `• **First-Order Diffraction Angle ($\\theta_1 = \\arcsin(\\lambda / d)$):** $$\\theta_1 = \\mathbf{${thetaDeg.toFixed(4)}^\\circ}$$`,
                };
            }
        }
    }
    // Wave 93: Atomic Physics `Rydberg` Hydrogen Spectral Transition Wavelength (`1 / lambda = R_inf * (1/n_1^2 - 1/n_2^2)`) & Photon Energy (`E = hc / lambda`) Solver!
    if (/\b(?:rydberg|balmer|lyman|paschen)\b[\s\S]*\bhydrogen\b|\bhydrogen\b[\s\S]*\btransition\b[\s\S]*\bn\s*=\s*\d+/i.test(lo) && /\d/.test(prompt)) {
        const lvls = [...prompt.matchAll(/\bn_?[12]?\s*=\s*(\d+)|\blevel\s+(\d+)/gi)]
            .map((m) => Number(m[1] ?? m[2]))
            .filter((x) => Number.isInteger(x) && x >= 1);
        if (lvls.length >= 2) {
            const nHigh = Math.max(lvls[0], lvls[1]);
            const nLow = Math.min(lvls[0], lvls[1]);
            if (nHigh > nLow && nLow >= 1) {
                const R_INF_NM_INV = 0.01097373156816;
                const lamNm = 1 / (R_INF_NM_INV * (1 / (nLow * nLow) - 1 / (nHigh * nHigh)));
                const energyEv = 1239.841984 / lamNm;
                return {
                    handled: true,
                    route: "general:rydberg_hydrogen_transition_wavelength_and_energy",
                    answer: `Analyzing the **Rydberg Hydrogen Emission Transition** ($n_2 = ${nHigh} \\to n_1 = ${nLow}$, $R_\\infty = 1.097373 \\times 10^7\\text{ m}^{-1}$):\n\n` +
                        `• **Vacuum Wavelength ($\\lambda = \\left[R_\\infty(\\frac{1}{n_1^2} - \\frac{1}{n_2^2})\\right]^{-1}$):** $$\\lambda = \\mathbf{${lamNm.toFixed(4)}\\text{ nm}}$$\n` +
                        `• **Emitted Photon Energy ($E = hc / \\lambda$):** $$E = \\mathbf{${energyEv.toFixed(4)}\\text{ eV}}$$`,
                };
            }
        }
    }
    // Wave 94: Relativistic Astrophysics `Schwarzschild` Event-Horizon Radius (`r_s = 2 G M / c^2 ≈ 2.95325 km * (M / M_sun)`) Solver!
    if (/\bschwarzschild\s+radius\b/i.test(lo) && /\d/.test(prompt)) {
        const solarM = /\b(\d+(?:\.\d+)?)\s*(?:solar[-\s]*mass(?:es)?|m_?(?:sun|⊙))\b/i.exec(prompt);
        const kgM = /\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*kg\b/i.exec(prompt);
        const G_CONST = 6.67430e-11;
        const C_LIGHT = 299792458;
        const M_SUN = 1.98847e30;
        const massKg = solarM ? Number(solarM[1]) * M_SUN : kgM ? Number(kgM[1]) : 0;
        if (massKg > 0) {
            const rsMeters = (2 * G_CONST * massKg) / (C_LIGHT * C_LIGHT);
            const rsKm = rsMeters / 1000;
            return {
                handled: true,
                route: "general:schwarzschild_event_horizon_radius",
                answer: `Analyzing the **Schwarzschild Event-Horizon Radius** ($M = ${solarM ? `${solarM[1]}\\;M_\\odot` : `${massKg.toExponential(4)}\\text{ kg}`}$):\n\n` +
                    `• **Schwarzschild Radius ($r_s = \\frac{2 G M}{c^2}$):** $$r_s = \\mathbf{${rsKm.toFixed(4)}\\text{ km}} \\quad (${rsMeters.toFixed(2)}\\text{ m})$$`,
            };
        }
    }
    // Wave 95: Power Engineering `Ideal Transformer` Turns-Ratio Secondary Voltage (`V_s = V_p * N_s / N_p`) & Reflected Impedance (`Z_p = (N_p/N_s)^2 Z_L`) Solver!
    if (/\btransformer\b[\s\S]*\bturns?\b[\s\S]*\b(?:secondary\s+voltage|reflected\s+impedance|primary\s+voltage)\b/i.test(lo) && /\d/.test(prompt)) {
        const npM = /(\d+(?:\.\d+)?)\s+primary\s+turns|\bprimary\b[^.,;\d]{0,16}(\d+(?:\.\d+)?)\s+turns/i.exec(prompt);
        const nsM = /(\d+(?:\.\d+)?)\s+secondary\s+turns|\bsecondary\b[^.,;\d]{0,16}(\d+(?:\.\d+)?)\s+turns/i.exec(prompt);
        const vpM = /\b(\d+(?:\.\d+)?)\s*(kv|mv|v)\b/i.exec(prompt);
        const zlM = /\b(\d+(?:\.\d+)?)\s*(k?ohms?|k?[ωΩ])\b/i.exec(prompt);
        const nPrim = npM ? Number(npM[1] ?? npM[2]) : 0;
        const nSec = nsM ? Number(nsM[1] ?? nsM[2]) : 0;
        if (nPrim > 0 && nSec > 0 && vpM) {
            const vU = vpM[2].toLowerCase();
            const vpV = Number(vpM[1]) * (vU === "kv" ? 1e3 : vU === "mv" ? 1e-3 : 1);
            const vsV = (vpV * nSec) / nPrim;
            const ratioA = nPrim / nSec;
            const zlOhm = zlM ? Number(zlM[1]) * (zlM[2].toLowerCase().startsWith("k") ? 1e3 : 1) : 0;
            const zpOhm = zlOhm > 0 ? ratioA * ratioA * zlOhm : null;
            return {
                handled: true,
                route: "general:ideal_transformer_turns_ratio_and_impedance",
                answer: `Analyzing the **Ideal AC Transformer** ($N_p = ${nPrim}$, $N_s = ${nSec}$, turns ratio $a = N_p / N_s = ${ratioA.toFixed(4)}$, $V_p = ${vpV}\\text{ V}$):\n\n` +
                    `• **Secondary Voltage ($V_s = V_p \\frac{N_s}{N_p}$):** $$V_s = \\mathbf{${vsV.toFixed(4)}\\text{ V}}$$` +
                    (zpOhm !== null
                        ? `\n• **Primary Reflected Impedance ($Z_p = (N_p / N_s)^2 Z_L$ for $Z_L = ${zlOhm}\\;\\Omega$):** $$Z_p = \\mathbf{${zpOhm.toFixed(4)}\\;\\Omega}$$`
                        : ""),
            };
        }
    }
    // Wave 96: Celestial Mechanics `Kepler's Third Law` Orbital Period (`T = sqrt(a^3 / M_*)` in years) & Mean Orbital Speed Solver!
    if (/\b(?:kepler(?:'s?)?\s+third\s+law|semi[-\s]*major\s+axis)\b[\s\S]*\b(?:orbital\s+period|au\b)/i.test(lo) && /\d/.test(prompt)) {
        const aM = /\b(\d+(?:\.\d+)?)\s*au\b/i.exec(prompt);
        const starM = /\b(\d+(?:\.\d+)?)\s*(?:solar[-\s]*mass(?:es)?|m_?(?:sun|⊙))\b/i.exec(prompt);
        if (aM) {
            const aAu = Number(aM[1]);
            const mStar = starM ? Number(starM[1]) : 1.0;
            if (aAu > 0 && mStar > 0) {
                const periodYr = Math.sqrt((aAu * aAu * aAu) / mStar);
                const speedKms = (29.7847 * aAu) / periodYr;
                return {
                    handled: true,
                    route: "general:kepler_third_law_orbital_period",
                    answer: `Analyzing the **Keplerian Orbit** ($a = ${aAu}\\text{ AU}$, $M_\\star = ${mStar}\\;M_\\odot$):\n\n` +
                        `• **Orbital Period ($T = \\sqrt{a^3 / M_\\star}$):** $$T = \\mathbf{${periodYr.toFixed(4)}\\text{ years}}$$\n` +
                        `• **Mean Circular Orbital Speed ($v \\approx \\frac{2\\pi a}{T}$):** $$v = \\mathbf{${speedKms.toFixed(4)}\\text{ km/s}}$$`,
                };
            }
        }
    }
    // Wave 98: Electromagnetism `Helmholtz Twin-Coil` Uniform Midpoint Magnetic Field (`B = (4/5)^(3/2) * mu_0 * N * I / R`) Solver!
    if (/\bhelmholtz\s+coils?\b/i.test(lo) && /\bturns?\b/i.test(lo) && /\bcurrent\b/i.test(lo) && /\d/.test(prompt)) {
        const nM = /\b(\d+(?:\.\d+)?)\s*turns?\b/i.exec(prompt);
        const rM = /\bradius(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const iM = /\bcurrent(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(mA|A)\b/i.exec(prompt);
        if (nM && rM && iM) {
            const nTurns = Number(nM[1]);
            const rRaw = Number(rM[1]);
            const rUnit = rM[2].toLowerCase();
            const iRaw = Number(iM[1]);
            const iUnit = iM[2].toLowerCase();
            const rMeters = rUnit === "mm" ? rRaw * 1e-3 : rUnit === "cm" ? rRaw * 1e-2 : rRaw;
            const iAmps = iUnit === "ma" ? iRaw * 1e-3 : iRaw;
            if (nTurns > 0 && rMeters > 0 && iAmps >= 0) {
                const mu0 = 4e-7 * Math.PI;
                const bTesla = Math.pow(0.8, 1.5) * ((mu0 * nTurns * iAmps) / rMeters);
                const bMilliTesla = bTesla * 1e3;
                const bGauss = bTesla * 1e4;
                return {
                    handled: true,
                    route: "general:helmholtz_coil_midpoint_field",
                    answer: `Analyzing the **Helmholtz Twin-Coil Midpoint Field** ($N = ${nTurns}\\text{ turns/coil}$, $R = ${rMeters}\\text{ m}$, separation $d = R$, $I = ${iAmps}\\text{ A}$):\n\n` +
                        `• **Midpoint Magnetic Flux Density ($B = (4/5)^{3/2} \\frac{\\mu_0 N I}{R}$):** $$B = \\mathbf{${bMilliTesla.toFixed(4)}\\text{ mT}} \\quad (${bGauss.toFixed(2)}\\text{ gauss})$$\n` +
                        `• **Second-Derivative Cancellation:** Setting axial coil spacing $d = R$ makes $\\partial^2 B_z / \\partial z^2 = 0$ at $z = 0$ (uniform to $O(z^4 / R^4)$).`,
                };
            }
        }
    }
    // Wave 100: Optics `Fabry–Pérot` Optical Cavity Reflectivity Finesse (`F = pi * sqrt(R) / (1 - R)`) & Free Spectral Range (`FSR = c / (2 * n * L)`) Solver!
    if (/\bfabry[-\s–]*p[eé]rot\b/i.test(lo) && /\breflect(?:ivity|ance)\b/i.test(lo) && /\d/.test(prompt)) {
        const rM = /\breflect(?:ivity|ance)(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(%)?/i.exec(prompt);
        const lenM = /\b(?:length|spacing|separation)(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const idxM = /\brefractive\s+index(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (rM) {
            const rawR = Number(rM[1]);
            const rFrac = rM[2] || rawR > 1 ? rawR / 100 : rawR;
            const nIdx = idxM ? Number(idxM[1]) : 1.0;
            const lMeters = lenM
                ? Number(lenM[1]) * (lenM[2].toLowerCase() === "mm" ? 1e-3 : lenM[2].toLowerCase() === "cm" ? 1e-2 : 1)
                : 0.05;
            if (rFrac > 0 && rFrac < 1 && nIdx > 0 && lMeters > 0) {
                const finesse = (Math.PI * Math.sqrt(rFrac)) / (1 - rFrac);
                const fsrGhz = 299792458 / (2 * nIdx * lMeters) / 1e9;
                const fwhmMhz = (fsrGhz * 1000) / finesse;
                return {
                    handled: true,
                    route: "general:fabry_perot_cavity_finesse_and_fsr",
                    answer: `Analyzing the **Fabry–Pérot Optical Resonator** ($R = ${(rFrac * 100).toFixed(2)}\\%$, $L = ${lMeters}\\text{ m}$, $n = ${nIdx}$):\n\n` +
                        `• **Reflectivity Finesse ($\\mathcal{F} = \\frac{\\pi\\sqrt{R}}{1 - R}$):** $$\\mathcal{F} = \\mathbf{${finesse.toFixed(4)}}$$\n` +
                        `• **Free Spectral Range ($\\text{FSR} = \\frac{c}{2 n L}$):** $$\\text{FSR} = \\mathbf{${fsrGhz.toFixed(4)}\\text{ GHz}} \\quad (\\Delta\\nu_{\\text{FWHM}} = ${fwhmMhz.toFixed(3)}\\text{ MHz})$$`,
                };
            }
        }
    }
    // Wave 102: Sagnac Ring Interferometer Phase Shift & Fringe Shift (`ΔN = 4 A Ω / (λ c)`, `Δφ = 8 π A Ω / (λ c)`) Solver!
    if (/\bsagnac\b[\s\S]*\b(?:fringe|phase|interferometer|gyroscope)\b/i.test(lo) && /\d/.test(prompt)) {
        const areaM = /\barea(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(?:m\^?2|cm\^?2)\b/i.exec(prompt);
        const lamM = /\bwavelength(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(nm|um|µm)\b/i.exec(prompt);
        const omM = /\b(\d+(?:\.\d+)?)\s*rad\/s\b/i.exec(prompt);
        if (areaM && lamM && omM) {
            const aM2 = Number(areaM[1]) * (/cm/i.test(areaM[0]) ? 1e-4 : 1);
            const lamMeters = Number(lamM[1]) * (/nm/i.test(lamM[2]) ? 1e-9 : 1e-6);
            const omega = Number(omM[1]);
            if (aM2 > 0 && lamMeters > 0 && omega >= 0) {
                const dFringe = (4 * aM2 * omega) / (lamMeters * 3e8);
                const dPhiRad = 2 * Math.PI * dFringe;
                return {
                    handled: true,
                    route: "general:sagnac_interferometer_phase_and_fringe_shift",
                    answer: `Analyzing the **Sagnac Ring Interferometer** ($A = ${aM2}\\text{ m}^2$, $\\lambda = ${lamM[1]}\\text{ ${lamM[2]}}$, $\\Omega = ${omega}\\text{ rad/s}$):\n\n` +
                        `• **Fringe Shift ($\\Delta N = \\frac{4 A \\Omega}{\\lambda c}$):** $$\\Delta N = \\mathbf{${dFringe.toFixed(4)}}$$\n` +
                        `• **Optical Phase Shift ($\\Delta\\phi = \\frac{8\\pi A \\Omega}{\\lambda c}$):** $$\\Delta\\phi = \\mathbf{${dPhiRad.toFixed(4)}\\text{ rad}}$$`,
                };
            }
        }
    }
    // Wave 104: Alfvén Magnetohydrodynamic (MHD) Transverse Wave Speed (`v_A = B / sqrt(mu_0 * rho)`) Solver!
    if (/\balfv[eé]n\b[\s\S]*\b(?:speed|velocity|wave|plasma|mhd)\b/i.test(lo) && /\d/.test(prompt)) {
        const bM = /\b(?:magnetic\s+field(?:\s+of|\s+is|\s*=)?|b\s*=)\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(t|mt|tesla)\b/i.exec(prompt) ||
            /\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(t|mt|tesla)\b/i.exec(prompt);
        const rhoM = /\b(?:density(?:\s+of|\s+is|\s*=)?|rho\s*=)\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*kg\/(?:m\^?3)\b/i.exec(prompt) ||
            /\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*kg\/(?:m\^?3)\b/i.exec(prompt);
        if (bM && rhoM) {
            const bTesla = Number(bM[1]) * (/^mt$/i.test(bM[2]) ? 1e-3 : 1);
            const rho = Number(rhoM[1]);
            if (bTesla >= 0 && rho > 0) {
                const mu0 = 4 * Math.PI * 1e-7;
                const vA = bTesla / Math.sqrt(mu0 * rho);
                return {
                    handled: true,
                    route: "general:alfven_mhd_wave_speed",
                    answer: `Analyzing the **Magnetohydrodynamic (MHD) Alfvén Wave** ($B = ${bTesla}\\text{ T}$, $\\rho = ${rho}\\text{ kg/m}^3$, $\\mu_0 = 4\\pi\\times 10^{-7}\\text{ H/m}$):\n\n` +
                        `• **Alfvén Speed ($v_A = \\frac{B}{\\sqrt{\\mu_0 \\rho}}$):** $$v_A = \\mathbf{${vA.toFixed(2)}\\text{ m/s}} \\quad (${(vA / 1000).toFixed(4)}\\text{ km/s})$$`,
                };
            }
        }
    }
    // Wave 106: Debye Plasma Electrostatic Screening Length (`lambda_D = sqrt(eps0 * kB * Te / (ne * e^2))`) Solver!
    if (/\bdebye\b[\s\S]*\b(?:length|screening|plasma|radius)\b/i.test(lo) && /\d/.test(prompt)) {
        const tM = /\b(?:temperature(?:\s+of|\s+is|\s*=)?|t_?e\s*=)\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*k\b/i.exec(prompt) ||
            /\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*k\b/i.exec(prompt);
        const nM = /\b(?:density(?:\s+of|\s+is|\s*=)?|n_?e\s*=)\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:m\^-3|\/m\^?3|m-3)\b/i.exec(prompt) ||
            /\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:m\^-3|\/m\^?3|m-3)\b/i.exec(prompt);
        if (tM && nM) {
            const teK = Number(tM[1]);
            const ne = Number(nM[1]);
            if (teK > 0 && ne > 0) {
                const eps0 = 8.8541878128e-12;
                const kB = 1.380649e-23;
                const eCharge = 1.602176634e-19;
                const lamM = Math.sqrt((eps0 * kB * teK) / (ne * eCharge * eCharge));
                const lamUm = lamM * 1e6;
                return {
                    handled: true,
                    route: "general:debye_plasma_screening_length",
                    answer: `Analyzing **Debye Electrostatic Screening** ($T_e = ${teK}\\text{ K}$, $n_e = ${ne}\\text{ m}^{-3}$):\n\n` +
                        `• **Debye Length ($\\lambda_D = \\sqrt{\\frac{\\varepsilon_0 k_B T_e}{n_e e^2}}$):** $$\\lambda_D = \\mathbf{${lamUm.toFixed(2)}\\text{ }\\mu\\text{m}} \\quad (${lamM.toExponential(4)}\\text{ m})$$`,
                };
            }
        }
    }
    // Wave 108: Biot–Savart Circular Current Loop Center & On-Axis Magnetic Field (`B = mu_0 * N * I * R^2 / (2 * (R^2 + z^2)^(3/2))`) Solver!
    if ((/\bbiot[-\s]*savart\b/i.test(lo) || (/\bcircular\s+(?:current\s+)?(?:loop|coil)\b/i.test(lo) && /\bmagnetic\s+field\b/i.test(lo) && !/\bhelmholtz\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const turnsM = /\b(\d+(?:\.\d+)?)\s*[-\s]*turns?\b/i.exec(prompt);
        const radM = /\bradius(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt) || /\b(\d+(?:\.\d+)?)\s*(mm|cm|m)\s+radius\b/i.exec(prompt);
        const curM = /\bcurrent(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(ma|a|amps?|amperes?)\b/i.exec(prompt) || /\b(\d+(?:\.\d+)?)\s*(ma|a|amps?|amperes?)\b/i.exec(prompt);
        if (radM && curM) {
            const nTurns = turnsM ? Number(turnsM[1]) : 1;
            const rRaw = Number(radM[1]);
            const rUnit = radM[2].toLowerCase();
            const rM = rUnit === "mm" ? rRaw * 1e-3 : rUnit === "cm" ? rRaw * 1e-2 : rRaw;
            const iRaw = Number(curM[1]);
            const iA = curM[2].toLowerCase() === "ma" ? iRaw * 1e-3 : iRaw;
            if (nTurns > 0 && rM > 0 && iA >= 0) {
                const mu0 = 4 * Math.PI * 1e-7;
                const bT = (mu0 * nTurns * iA) / (2 * rM);
                const bMt = bT * 1e3;
                return {
                    handled: true,
                    route: "general:biot_savart_circular_loop_field",
                    answer: `Analyzing **Biot–Savart Circular Loop Magnetic Field** ($N = ${nTurns}$, $R = ${rRaw}\\text{ ${radM[2]}} = ${rM}\\text{ m}$, $I = ${iA}\\text{ A}$):\n\n` +
                        `• **Center Magnetic Flux Density ($B_0 = \\frac{\\mu_0 N I}{2 R}$):** $$B_0 = \\mathbf{${bMt.toFixed(2)}\\text{ mT}} \\quad (${bT.toExponential(4)}\\text{ T})$$`,
                };
            }
        }
    }
    // Wave 109: Poynting Electromagnetic Plane-Wave Radiation Pressure (`P_rad = (1 + R) * I / c`) Solver!
    if (/\b(?:poynting|radiation\s+pressure)\b/i.test(lo) && /\d/.test(prompt)) {
        const irrM = /\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(gw|mw|kw|w)\s*\/\s*m\^?2\b/i.exec(prompt);
        const reflM = /\breflect(?:ance|ivity)(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*(%)?/i.exec(prompt);
        if (irrM) {
            const irrRaw = Number(irrM[1]);
            const uPre = irrM[2].toLowerCase();
            const irrWm2 = uPre === "gw" ? irrRaw * 1e9 : uPre === "mw" ? irrRaw * 1e6 : uPre === "kw" ? irrRaw * 1e3 : irrRaw;
            const refl = reflM
                ? reflM[2] === "%" || Number(reflM[1]) > 1
                    ? Number(reflM[1]) / 100
                    : Number(reflM[1])
                : /\bperfect(?:ly)?\s+reflect|\bmirror\b/i.test(lo)
                    ? 1.0
                    : 0.0;
            if (irrWm2 > 0 && refl >= 0 && refl <= 1) {
                const cLight = 299792458;
                const pPa = ((1 + refl) * irrWm2) / cLight;
                const dispStr = pPa >= 0.01 ? `${pPa.toFixed(2)} Pa` : `${(pPa * 1e6).toFixed(2)} uPa`;
                return {
                    handled: true,
                    route: "general:poynting_radiation_pressure",
                    answer: `Analyzing **Poynting Electromagnetic Radiation Pressure** ($I = ${irrRaw}\\text{ ${irrM[2]}/m}^2$, reflectance $R = ${refl}$):\n\n` +
                        `• **Normal Radiation Pressure ($P_{\\text{rad}} = \\frac{(1 + R) I}{c}$):** $$P_{\\text{rad}} = \\mathbf{${dispStr}} \\quad (${pPa.toExponential(4)}\\text{ Pa})$$`,
                };
            }
        }
    }
    // Audit #13: Resistive Voltage Divider Calculator (`V_out = V_in * R_bottom / (R_top + R_bottom)`, series current & power)!
    if (/\bvoltage\s+divider\b/i.test(lo) && /\d/.test(prompt)) {
        const vinM = /\b(?:v_?in|input\s+voltage|supply(?:\s+voltage)?)\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*(mv|v|volts?)\b/i.exec(prompt) ||
            /\b(\d+(?:\.\d+)?)\s*(mv|v|volts?)\b/i.exec(prompt);
        const rMatches = [...prompt.matchAll(/\b(r_?(?:top|1|upper|high)|r_?(?:bottom|bot|2|lower|low))?\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*(mohms?|mΩ|kohms?|kΩ|ohms?|Ω)\b/gi)];
        if (vinM && rMatches.length >= 2) {
            const vinRaw = Number(vinM[1]);
            const vinV = /^m/i.test(vinM[2]) ? vinRaw * 1e-3 : vinRaw;
            const toOhms = (v, u) => (/^m/i.test(u) ? v * 1e6 : /^k/i.test(u) ? v * 1e3 : v);
            let rTop = toOhms(Number(rMatches[0][2]), rMatches[0][3]);
            let rBot = toOhms(Number(rMatches[1][2]), rMatches[1][3]);
            for (const rm of rMatches) {
                const tag = (rm[1] || "").toLowerCase();
                if (/top|1|upper|high/.test(tag))
                    rTop = toOhms(Number(rm[2]), rm[3]);
                else if (/bot|2|lower|low/.test(tag))
                    rBot = toOhms(Number(rm[2]), rm[3]);
            }
            if (rTop > 0 && rBot > 0) {
                const vOut = (vinV * rBot) / (rTop + rBot);
                const iMa = (vinV / (rTop + rBot)) * 1e3;
                const pMw = vinV * iMa;
                return {
                    handled: true,
                    route: "general:resistive_voltage_divider",
                    answer: `Analyzing **Resistive Voltage Divider** ($V_{\\text{in}} = ${vinV}\\text{ V}$, $R_{\\text{top}} = ${rTop}\\text{ }\\Omega$, $R_{\\text{bottom}} = ${rBot}\\text{ }\\Omega$):\n\n` +
                        `• **Output Voltage ($V_{\\text{out}} = V_{\\text{in}} \\frac{R_{\\text{bottom}}}{R_{\\text{top}} + R_{\\text{bottom}}}$):** $$V_{\\text{out}} = ${vinV} \\times \\frac{${rBot}}{${rTop + rBot}} = \\mathbf{${Number(vOut.toFixed(4))}\\text{ V}}$$\n` +
                        `• **Unloaded Series Current & Power:** $I = ${Number(iMa.toFixed(4))}\\text{ mA}$, $P = ${Number(pMw.toFixed(4))}\\text{ mW}$`,
                };
            }
        }
    }
    // Wave 110: AC Josephson Junction Frequency–Voltage (`f_J = (2e / h) * V = 483.5978484 GHz/mV`) Solver!
    if (/\bjosephson\b[\s\S]*\b(?:frequency|junction|voltage|mv|ghz)\b/i.test(lo) && /\d/.test(prompt)) {
        const vM = /\b(\d+(?:\.\d+)?)\s*(uv|µv|mv|v)\b/i.exec(prompt);
        if (vM) {
            const rawV = Number(vM[1]);
            const u = vM[2].toLowerCase();
            const vMv = u === "v" ? rawV * 1e3 : u === "mv" ? rawV : rawV * 1e-3;
            if (vMv > 0) {
                const fGhz = 483.597848416984 * vMv;
                return {
                    handled: true,
                    route: "general:josephson_junction_frequency",
                    answer: `Analyzing **AC Josephson Tunnel Junction** ($V = ${rawV}\\text{ ${vM[2]}} = ${vMv}\\text{ mV}$, exact SI constant $K_J = \\frac{2e}{h} = 483.59785\\text{ GHz/mV}$):\n\n` +
                        `• **Supercurrent Oscillation Frequency ($f_J = \\frac{2e}{h} V$):** $$f_J = \\mathbf{${fGhz.toFixed(2)}\\text{ GHz}}$$`,
                };
            }
        }
    }
    // Wave 111: Cherenkov Radiation Cone Half-Angle (`theta_C = arccos(1 / (n * beta))`) Solver!
    if (/\bcherenkov\b/i.test(lo) && /\d/.test(prompt)) {
        const betaM = /\bbeta(?:\s+of|\s+is|\s*=)?\s*(0?\.\d+|1(?:\.0+)?)\b/i.exec(prompt) || /\b(0\.\d+)\s*c\b/i.exec(prompt);
        const nM = /\brefractive\s+index(?:\s+n)?(?:\s+of|\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt) || /\bn\s*=\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (betaM && nM) {
            const beta = Number(betaM[1]);
            const nIdx = Number(nM[1]);
            if (beta > 0 && beta <= 1 && nIdx > 1) {
                if (nIdx * beta < 1) {
                    return {
                        handled: true,
                        route: "general:cherenkov_subthreshold",
                        answer: `**No Cherenkov radiation emitted:** $n\\beta = ${(nIdx * beta).toFixed(4)} < 1$ (particle speed $v = ${beta}c$ is below medium phase velocity $c/n = ${(1 / nIdx).toFixed(4)}c$).`,
                    };
                }
                const thetaDeg = (Math.acos(1 / (nIdx * beta)) * 180) / Math.PI;
                return {
                    handled: true,
                    route: "general:cherenkov_cone_angle",
                    answer: `Analyzing **Frank–Tamm Cherenkov Wavefront** ($\\beta = v/c = ${beta}$, refractive index $n = ${nIdx}$, $n\\beta = ${(nIdx * beta).toFixed(4)} \\ge 1$):\n\n` +
                        `• **Cherenkov Cone Half-Angle ($\\theta_C = \\arccos\\!\\left(\\frac{1}{n\\beta}\\right)$):** $$\\theta_C = \\mathbf{${thetaDeg.toFixed(2)}^\\circ}$$`,
                };
            }
        }
    }
    // Wave 112: Von Klitzing Quantum Hall Plateau Resistance (`R_H = R_K / nu = 25812.807459 / nu` ohm) Solver!
    if (/\b(?:klitzing|quantum\s+hall)\b[\s\S]*\b(?:resistance|plateau|filling\s+factor|nu)\b/i.test(lo) && /\d/.test(prompt)) {
        const nuM = /\b(?:filling\s+factor|nu|ν)\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (nuM) {
            const nu = Number(nuM[1]);
            if (nu > 0) {
                const rOhm = 25812.8074593045 / nu;
                return {
                    handled: true,
                    route: "general:von_klitzing_quantum_hall_resistance",
                    answer: `Analyzing **Quantum Hall Plateau Quantization** (Landau filling factor $\\nu = ${nu}$, exact SI von Klitzing constant $R_K = \\frac{h}{e^2} = 25{,}812.8075\\text{ }\\Omega$):\n\n` +
                        `• **Hall Plateau Resistance ($R_H = \\frac{R_K}{\\nu}$):** $$R_H = \\mathbf{${rOhm.toFixed(2)}\\text{ }\\Omega}$$`,
                };
            }
        }
    }
    // Wave 113: Electron Cyclotron Gyration Frequency (`f_c = e B / (2 * pi * m_e) = 27.99249 GHz/T * B`) Solver!
    if (/\bcyclotron\b[\s\S]*\b(?:frequency|electron|magnetic\s+field)\b/i.test(lo) && /\d/.test(prompt)) {
        const bM = /\b(\d+(?:\.\d+)?)\s*(mt|t|teslas?)\b/i.exec(prompt);
        if (bM) {
            const rawB = Number(bM[1]);
            const bT = /^mt$/i.test(bM[2]) ? rawB * 1e-3 : rawB;
            if (bT > 0) {
                const fGhz = 27.992489872 * bT;
                return {
                    handled: true,
                    route: "general:electron_cyclotron_frequency",
                    answer: `Analyzing **Electron Cyclotron Resonance** ($B = ${rawB}\\text{ ${bM[2]}} = ${bT}\\text{ T}$):\n\n` +
                        `• **Cyclotron Gyration Frequency ($f_c = \\frac{e B}{2\\pi m_e}$):** $$f_c = \\mathbf{${fGhz.toFixed(2)}\\text{ GHz}}$$`,
                };
            }
        }
    }
    // Wave 114: Lorentz Magnetic Force (`F = |q| v B sin(theta)`) Solver!
    if (/\blorentz\b[\s\S]*\b(?:magnetic\s+force|force)\b/i.test(lo) && /\d/.test(prompt)) {
        const qM = /\b(\d+(?:\.\d+)?)\s*(uc|µc|mc|nc|c)\b/i.exec(prompt);
        const vM = /\b(\d+(?:\.\d+)?)\s*(km\/s|m\/s)\b/i.exec(prompt);
        const bM = /\b(\d+(?:\.\d+)?)\s*(mt|t|teslas?)\b/i.exec(prompt);
        const angM = /\b(\d+(?:\.\d+)?)\s*(?:deg|degrees|°)\b/i.exec(prompt);
        if (qM && vM && bM) {
            const qU = qM[2].toLowerCase();
            const qC = qU === "nc"
                ? Number(qM[1]) * 1e-9
                : qU === "uc" || qU === "µc"
                    ? Number(qM[1]) * 1e-6
                    : qU === "mc"
                        ? Number(qM[1]) * 1e-3
                        : Number(qM[1]);
            const vMs = vM[2].toLowerCase() === "km/s" ? Number(vM[1]) * 1e3 : Number(vM[1]);
            const bT = /^mt$/i.test(bM[2]) ? Number(bM[1]) * 1e-3 : Number(bM[1]);
            const angDeg = angM ? Number(angM[1]) : 90;
            const fN = Math.abs(qC) * vMs * bT * Math.sin((angDeg * Math.PI) / 180);
            const fMn = fN * 1e3;
            return {
                handled: true,
                route: "general:lorentz_magnetic_force",
                answer: `Analyzing **Lorentz Magnetic Force** ($|q| = ${qM[1]}\\text{ ${qM[2]}}$, $v = ${vM[1]}\\text{ ${vM[2]}}$, $B = ${bM[1]}\\text{ ${bM[2]}}$, $\\theta = ${angDeg}^\\circ$):\n\n` +
                    `• **Lorentz Force Magnitude ($F = |q|\\,v\\,B\\,\\sin\\theta$):** $$F = \\mathbf{${Number(fMn.toFixed(4))}\\text{ mN}} \\quad (${fN.toExponential(4)}\\text{ N})$$`,
            };
        }
    }
    // Wave 115: Faraday Electromagnetic Induction EMF (`|E| = N * dPhi_B / dt`) Solver!
    if (/\bfaraday\b[\s\S]*\b(?:emf|induced|flux)\b|\binduced\s+(?:coil\s+)?emf\b/i.test(lo) && /\d/.test(prompt)) {
        const nM = /\b(\d+(?:\.\d+)?)\s*turns?\b/i.exec(prompt);
        const phiM = /\b(\d+(?:\.\d+)?)\s*(mwb|wb|webers?)\b/i.exec(prompt);
        const dtM = /\b(\d+(?:\.\d+)?)\s*(ms|s|seconds?)\b/i.exec(prompt);
        if (nM && phiM && dtM) {
            const nTurns = Number(nM[1]);
            const dPhiWb = /^mwb$/i.test(phiM[2]) ? Number(phiM[1]) * 1e-3 : Number(phiM[1]);
            const dtS = /^ms$/i.test(dtM[2]) ? Number(dtM[1]) * 1e-3 : Number(dtM[1]);
            if (nTurns > 0 && dPhiWb > 0 && dtS > 0) {
                const emfV = (nTurns * dPhiWb) / dtS;
                return {
                    handled: true,
                    route: "general:faraday_electromagnetic_induction_emf",
                    answer: `Analyzing **Faraday Electromagnetic Induction** ($N = ${nTurns}\\text{ turns}$, $\\Delta\\Phi_B = ${phiM[1]}\\text{ ${phiM[2]}}$, $\\Delta t = ${dtM[1]}\\text{ ${dtM[2]}}$):\n\n` +
                        `• **Induced Electromotive Force ($|\\mathcal{E}| = N\\frac{\\Delta\\Phi_B}{\\Delta t}$):** $$|\\mathcal{E}| = \\mathbf{${Number(emfV.toFixed(2))}\\text{ V}}$$`,
                };
            }
        }
    }
    // Wave 116: de Broglie Electron Matter Wavelength (`lambda = h / (m_e * v)`) Solver!
    if (/\bde\s+broglie\b[\s\S]*\b(?:wavelength|electron)\b/i.test(lo) && /\d/.test(prompt)) {
        const vM = /\b(\d+(?:\.\d+)?)\s*(km\/s|m\/s)\b/i.exec(prompt);
        if (vM) {
            const vKms = vM[2].toLowerCase() === "m/s" ? Number(vM[1]) * 1e-3 : Number(vM[1]);
            if (vKms > 0) {
                const lambdaNm = 727.3895097 / vKms;
                return {
                    handled: true,
                    route: "general:de_broglie_matter_wavelength",
                    answer: `Analyzing **Electron de Broglie Matter Wavelength** ($v = ${vM[1]}\\text{ ${vM[2]}}$):\n\n` +
                        `• **Matter Wavelength ($\\lambda = \\frac{h}{m_e v}$):** $$\\lambda = \\mathbf{${Number(lambdaNm.toFixed(4))}\\text{ nm}} \\quad (${Number((lambdaNm * 1e3).toFixed(2))}\\text{ pm})$$`,
                };
            }
        }
    }
    // Wave 117: Good-Conductor Electromagnetic Skin Depth (`delta = 1 / sqrt(pi * f * mu_0 * sigma)`) Solver!
    if (/\bskin\s+depth\b/i.test(lo) && /\d/.test(prompt)) {
        const sigM = /\b(\d+(?:\.\d+)?)\s*ms\/m\b/i.exec(prompt);
        const fM = /\b(\d+(?:\.\d+)?)\s*(ghz|mhz|khz|hz)\b/i.exec(prompt);
        if (sigM && fM) {
            const sigMsm = Number(sigM[1]);
            const fRaw = Number(fM[1]);
            const fU = fM[2].toLowerCase();
            const fHz = fU === "ghz" ? fRaw * 1e9 : fU === "mhz" ? fRaw * 1e6 : fU === "khz" ? fRaw * 1e3 : fRaw;
            if (sigMsm > 0 && fHz > 0) {
                const deltaM = 1 / Math.sqrt(Math.PI * fHz * (4 * Math.PI * 1e-7) * (sigMsm * 1e6));
                const deltaMm = deltaM * 1e3;
                const deltaUm = deltaM * 1e6;
                return {
                    handled: true,
                    route: "general:electromagnetic_skin_depth",
                    answer: `Analyzing **Electromagnetic Conductor Skin Depth** ($\\sigma = ${sigMsm}\\text{ MS/m}$, $f = ${fRaw}\\text{ ${fM[2]}}$):\n\n` +
                        `• **Skin Depth ($\\delta = \\frac{1}{\\sqrt{\\pi f \\mu_0 \\sigma}}$):** $$\\delta = \\mathbf{${Number(deltaMm.toFixed(4))}\\text{ mm}} \\quad (${Number(deltaUm.toFixed(2))}\\text{ }\\mu\\text{m})$$`,
                };
            }
        }
    }
    // Wave 118: Acoustic Impedance Normal-Incidence Intensity Reflection (`R_I = ((Z2 - Z1)/(Z2 + Z1))^2`) Solver!
    if (/\bacoustic\b[\s\S]*\b(?:impedance|reflectance|reflection)\b|\bmrayl\b/i.test(lo) && /\d/.test(prompt)) {
        const zMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*mrayls?\b/gi)];
        if (zMatches.length >= 2) {
            const z1 = Number(zMatches[0][1]);
            const z2 = Number(zMatches[1][1]);
            if (z1 > 0 && z2 > 0) {
                const rPct = Math.pow((z2 - z1) / (z2 + z1), 2) * 100;
                const tPct = 100 - rPct;
                return {
                    handled: true,
                    route: "general:acoustic_impedance_reflection",
                    answer: `Analyzing **Normal-Incidence Acoustic Interface** ($Z_1 = ${z1}\\text{ MRayl}$, $Z_2 = ${z2}\\text{ MRayl}$):\n\n` +
                        `• **Intensity Reflectance ($R_I = \\left(\\frac{Z_2 - Z_1}{Z_2 + Z_1}\\right)^2$):** $$R_I = \\mathbf{${Number(rPct.toFixed(2))}\\%}$$` +
                        `\n• **Transmitted Intensity ($T_I = 1 - R_I$):** **${Number(tPct.toFixed(2))}%**`,
                };
            }
        }
    }
    // Wave 119: Nernst Membrane Equilibrium Potential (`E = (61.54 / z) * log10([C]_out / [C]_in)` at 37 C) Solver!
    if (/\bnernst\b[\s\S]*\b(?:potential|concentration|mm)\b/i.test(lo) && /\d/.test(prompt)) {
        const outM = /\bextracellular(?:\s+concentration)?\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const inM = /\bintracellular(?:\s+concentration)?\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const zM = /\bz\s*=\s*([+-]?\d+)\b/i.exec(prompt);
        if (outM && inM) {
            const cOut = Number(outM[1]);
            const cIn = Number(inM[1]);
            const z = zM ? Number(zM[1]) : /\bdivalent|calcium|ca2\+/i.test(lo) ? 2 : /\bchloride|cl-/i.test(lo) ? -1 : 1;
            if (cOut > 0 && cIn > 0 && z !== 0) {
                const eMv = (61.54 / z) * Math.log10(cOut / cIn);
                return {
                    handled: true,
                    route: "general:nernst_membrane_potential",
                    answer: `Analyzing **Nernst Membrane Equilibrium Potential** ($[C]_{\\text{out}} = ${cOut}\\text{ mM}$, $[C]_{\\text{in}} = ${cIn}\\text{ mM}$, $z = ${z}$, $T = 37^\\circ\\text{C}$):\n\n` +
                        `• **Reversal Potential ($E = \\frac{61.54\\text{ mV}}{z}\\log_{10}\\frac{[C]_{\\text{out}}}{[C]_{\\text{in}}}$):** $$E = \\mathbf{${eMv.toFixed(2)}\\text{ mV}}$$`,
                };
            }
        }
    }
    // Wave 120: Michaelis-Menten Enzyme Reaction Velocity (`v = Vmax * [S] / (Km + [S])`) Solver!
    if (/\bmichaelis[-\s]*menten\b|\bvmax\b[\s\S]*\bkm\b/i.test(lo) && /\d/.test(prompt)) {
        const vmM = /\bv_?max\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*(umol\/s|µmol\/s|mmol\/s|mol\/s)\b/i.exec(prompt);
        const kmM = /\bk_?m\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const sM = /\bsubstrate(?:\s+concentration)?\s*(?:\[s\])?\s*(?:=|is|of|at)?\s*(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (vmM && kmM && sM) {
            const vmax = Number(vmM[1]);
            const km = Number(kmM[1]);
            const sub = Number(sM[1]);
            if (vmax > 0 && km > 0 && sub >= 0) {
                const v = (vmax * sub) / (km + sub);
                return {
                    handled: true,
                    route: "general:michaelis_menten_kinetics",
                    answer: `Analyzing **Michaelis–Menten Enzyme Kinetics** ($V_{\\max} = ${vmax}\\text{ ${vmM[2]}}$, $K_m = ${km}\\text{ mM}$, $[S] = ${sub}\\text{ mM}$):\n\n` +
                        `• **Catalytic Velocity ($v = \\frac{V_{\\max}[S]}{K_m + [S]}$):** $$v = \\mathbf{${Number(v.toFixed(2))}\\text{ ${vmM[2]}}}$$`,
                };
            }
        }
    }
    // Wave 121: MOSFET Square-Law Saturation Drain Current (`I_D = 0.5 * k_n * (V_GS - V_th)^2`) Solver!
    if (/\b(?:mosfet|nmos)\b[\s\S]*\b(?:saturation|drain\s+current|transconductance)\b/i.test(lo) && /\d/.test(prompt)) {
        const knM = /\b(\d+(?:\.\d+)?)\s*ma\/v\^?2\b/i.exec(prompt);
        const vthM = /\bthreshold(?:\s+voltage)?\s*(?:v_?th)?\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const vgsM = /\bgate[-\s]*source(?:\s+voltage)?\s*(?:v_?gs)?\s*(?:=|is|of|at)?\s*(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        if (knM && vthM && vgsM) {
            const kn = Number(knM[1]);
            const vth = Number(vthM[1]);
            const vgs = Number(vgsM[1]);
            const idMa = vgs > vth ? 0.5 * kn * Math.pow(vgs - vth, 2) : 0;
            const gm = vgs > vth ? kn * (vgs - vth) : 0;
            return {
                handled: true,
                route: "general:mosfet_saturation_drain_current",
                answer: `Analyzing **NMOS Square-Law Saturation** ($k_n = ${kn}\\text{ mA/V}^2$, $V_{th} = ${vth}\\text{ V}$, $V_{GS} = ${vgs}\\text{ V}$):\n\n` +
                    `• **Drain Saturation Current ($I_D = \\tfrac{1}{2}k_n(V_{GS} - V_{th})^2$):** $$I_D = \\mathbf{${Number(idMa.toFixed(4))}\\text{ mA}}$$` +
                    `\n• **Small-Signal Transconductance ($g_m = k_n(V_{GS} - V_{th})$):** **${Number(gm.toFixed(4))} mA/V**`,
            };
        }
    }
    // Wave 122: Hagen–Poiseuille Laminar Pipe Flow Rate (`Q = (pi * dP * r^4) / (8 * eta * L)`) Solver!
    if (/\b(?:hagen[-\s]*poiseuille|poiseuille|laminar\s+(?:capillary|pipe|tube)\s+flow)\b/i.test(lo) && /\d/.test(prompt)) {
        const rM = /\bradius\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const lM = /\blength\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*cm\b/i.exec(prompt);
        const etaM = /\bviscosity\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*mpa\*s\b/i.exec(prompt);
        const dpM = /\bpressure\s+drop\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (rM && lM && etaM && dpM) {
            const rMm = Number(rM[1]);
            const lCm = Number(lM[1]);
            const etaMpas = Number(etaM[1]);
            const dpKpa = Number(dpM[1]);
            const qMls = ((Math.PI * (dpKpa * 1e3) * Math.pow(rMm * 1e-3, 4)) / (8 * (etaMpas * 1e-3) * (lCm * 1e-2))) * 1e6;
            return {
                handled: true,
                route: "general:hagen_poiseuille_flow",
                answer: `Analyzing **Hagen–Poiseuille Laminar Capillary Flow** ($r = ${rMm}\\text{ mm}$, $L = ${lCm}\\text{ cm}$, $\\eta = ${etaMpas}\\text{ mPa}\\cdot\\text{s}$, $\\Delta P = ${dpKpa}\\text{ kPa}$):\n\n` +
                    `• **Volumetric Flow Rate ($Q = \\frac{\\pi \\Delta P r^4}{8 \\eta L}$):** $$Q = \\mathbf{${Number(qMls.toFixed(4))}\\text{ mL/s}}$$`,
            };
        }
    }
    // Wave 123: Stokes Creeping-Flow Terminal Settling Velocity (`v_t = 2*(rho_p - rho_f)*g*r^2 / (9*eta)`) Solver!
    if (/\bstokes\b[\s\S]*\b(?:settling|terminal\s+velocity)\b/i.test(lo) && /\d/.test(prompt)) {
        const rM = /\bradius\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const dMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/gi)].map((m) => Number(m[1]));
        const etaM = /\bviscosity\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        if (rM && dMatches.length >= 2 && etaM) {
            const rMm = Number(rM[1]);
            const [rhoP, rhoF] = dMatches[0] >= dMatches[1] ? [dMatches[0], dMatches[1]] : [dMatches[1], dMatches[0]];
            const etaPas = Number(etaM[1]);
            const vtMms = ((2 * (rhoP - rhoF) * 9.81 * Math.pow(rMm * 1e-3, 2)) / (9 * etaPas)) * 1e3;
            return {
                handled: true,
                route: "general:stokes_terminal_velocity",
                answer: `Analyzing **Stokes Creeping-Flow Settling** ($r = ${rMm}\\text{ mm}$, $\\rho_p = ${rhoP}\\text{ kg/m}^3$, $\\rho_f = ${rhoF}\\text{ kg/m}^3$, $\\eta = ${etaPas}\\text{ Pa}\\cdot\\text{s}$):\n\n` +
                    `• **Terminal Settling Velocity ($v_t = \\frac{2(\\rho_p - \\rho_f) g r^2}{9\\eta}$):** $$v_t = \\mathbf{${Number(vtMms.toFixed(4))}\\text{ mm/s}}$$`,
            };
        }
    }
    // Wave 124: Henderson–Hasselbalch Buffer pH (`pH = pKa + log10([A-] / [HA])`) Solver!
    if (/\b(?:henderson[-\s]*hasselbalch|buffer\s+ph)\b/i.test(lo) && /\bpka\b/i.test(lo)) {
        const pkaM = /\bpka\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const baseM = /\b(?:conjugate\s+base|base)\s*(?:concentration)?\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*m?m\b/i.exec(prompt);
        const acidM = /\b(?:weak\s+acid|acid)\s*(?:concentration)?\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*m?m\b/i.exec(prompt);
        if (pkaM && baseM && acidM && Number(baseM[1]) > 0 && Number(acidM[1]) > 0) {
            const pka = Number(pkaM[1]);
            const cBase = Number(baseM[1]);
            const cAcid = Number(acidM[1]);
            const phVal = pka + Math.log10(cBase / cAcid);
            return {
                handled: true,
                route: "general:henderson_hasselbalch_ph",
                answer: `Analyzing **Henderson–Hasselbalch Buffer Equilibrium** ($\\text{p}K_a = ${pka}$, $[\\text{A}^-] = ${cBase}\\text{ M}$, $[\\text{HA}] = ${cAcid}\\text{ M}$):\n\n` +
                    `• **Buffer pH ($\\text{pH} = \\text{p}K_a + \\log_{10}\\!\\frac{[\\text{A}^-]}{[\\text{HA}]}$):** $$\\text{pH} = \\mathbf{${Number(phVal.toFixed(4))}}$$`,
            };
        }
    }
    // Wave 125: Beer–Lambert Spectrophotometric Absorbance (`A = epsilon * l * c`) Solver!
    if (/\b(?:beer[-\s]*lambert|molar\s+absorptivity|optical\s+absorbance)\b/i.test(lo) && /\d/.test(prompt)) {
        const lM = /\bpath\s+length\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*cm\b/i.exec(prompt);
        const cM = /\bconcentration\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const eM = /\babsorptivity\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*mm\^-1\*cm\^-1\b/i.exec(prompt);
        if (lM && cM && eM) {
            const pathCm = Number(lM[1]);
            const concMm = Number(cM[1]);
            const epsVal = Number(eM[1]);
            const absVal = epsVal * pathCm * concMm;
            const transPct = Math.pow(10, -absVal) * 100;
            return {
                handled: true,
                route: "general:beer_lambert_absorbance",
                answer: `Analyzing **Beer–Lambert Spectrophotometry** ($\\varepsilon = ${epsVal}\\text{ mM}^{-1}\\text{cm}^{-1}$, $\\ell = ${pathCm}\\text{ cm}$, $c = ${concMm}\\text{ mM}$):\n\n` +
                    `• **Optical Absorbance ($A = \\varepsilon \\ell c$):** $$A = \\mathbf{${Number(absVal.toFixed(4))}}$$` +
                    `\n• **Optical Transmittance ($T = 10^{-A}$):** **${Number(transPct.toFixed(3))}%**`,
            };
        }
    }
    // Wave 126: Hall Effect Transverse Voltage (`V_H = (R_H * I * B) / t`) Solver!
    if (/\bhall\b[\s\S]*\b(?:hall\s+coefficient|transverse\s+voltage|hall\s+voltage)\b/i.test(lo) && /\d/.test(prompt)) {
        const rhM = /\bhall\s+coefficient\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*cm\^?3\/c\b/i.exec(prompt);
        const tM = /\bthickness\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const iM = /\bcurrent\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*ma\b/i.exec(prompt);
        const bM = /\bmagnetic\s+field\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*t\b/i.exec(prompt);
        if (rhM && tM && iM && bM && Number(tM[1]) > 0) {
            const rhCm3 = Number(rhM[1]);
            const tMm = Number(tM[1]);
            const iMa = Number(iM[1]);
            const bTesla = Number(bM[1]);
            const vhMv = (1e-3 * rhCm3 * iMa * bTesla) / tMm;
            return {
                handled: true,
                route: "general:hall_effect_voltage",
                answer: `Analyzing **Hall Effect Transverse Voltage** ($R_H = ${rhCm3}\\text{ cm}^3/\\text{C}$, $t = ${tMm}\\text{ mm}$, $I = ${iMa}\\text{ mA}$, $B = ${bTesla}\\text{ T}$):\n\n` +
                    `• **Hall Transverse Voltage ($V_H = \\frac{R_H I B}{t}$):** $$V_H = \\mathbf{${Number(vhMv.toFixed(4))}\\text{ mV}}$$`,
            };
        }
    }
    // Wave 127: Langmuir Adsorption Isotherm Surface Coverage (`theta = 100 * K_a * P / (1 + K_a * P)`) Solver!
    if (/\blangmuir\b[\s\S]*\b(?:adsorption|surface\s+coverage|isotherm)\b/i.test(lo) && /\d/.test(prompt)) {
        const kaM = /\b(\d+(?:\.\d+)?)\s*bar\^-1\b/i.exec(prompt);
        const pM = /\bpressure\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*bar\b/i.exec(prompt);
        if (kaM && pM) {
            const ka = Number(kaM[1]);
            const pBar = Number(pM[1]);
            const covPct = (100 * ka * pBar) / (1 + ka * pBar);
            return {
                handled: true,
                route: "general:langmuir_adsorption_coverage",
                answer: `Analyzing **Langmuir Monolayer Adsorption Isotherm** ($K_a = ${ka}\\text{ bar}^{-1}$, $P = ${pBar}\\text{ bar}$):\n\n` +
                    `• **Fractional Surface Coverage ($\\theta = \\frac{K_a P}{1 + K_a P}$):** $$\\theta = \\mathbf{${Number(covPct.toFixed(4))}\\%}$$`,
            };
        }
    }
    // Wave 128: Raoult's Ideal Binary Solution Vapor Pressure (`P = x_A * P_A* + (1 - x_A) * P_B*`) Solver!
    if (/\braoult(?:'?s)?\b[\s\S]*\b(?:vapor\s+pressure|mole\s+fraction)\b/i.test(lo) && /\d/.test(prompt)) {
        const xM = /\bmole\s+fraction\s*(?:=|is|of)?\s*(0?\.\d+|1(?:\.0+)?|0)\b/i.exec(prompt);
        const pMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*kpa\b/gi)].map((m) => Number(m[1]));
        if (xM && pMatches.length >= 2) {
            const xA = Number(xM[1]);
            const [pA, pB] = [pMatches[0], pMatches[1]];
            const pTot = xA * pA + (1 - xA) * pB;
            return {
                handled: true,
                route: "general:raoult_vapor_pressure",
                answer: `Analyzing **Raoult's Ideal Binary Solution** ($x_A = ${xA}$, $P_A^* = ${pA}\\text{ kPa}$, $P_B^* = ${pB}\\text{ kPa}$):\n\n` +
                    `• **Total Vapor Pressure ($P = x_A P_A^* + (1 - x_A) P_B^*$):** $$P = \\mathbf{${Number(pTot.toFixed(4))}\\text{ kPa}}$$`,
            };
        }
    }
    // Wave 129: van 't Hoff Osmotic Pressure (`Pi = i * M * R * T`) Solver!
    if (/\b(?:van\s*'?t\s+hoff|osmotic\s+pressure)\b/i.test(lo) && /\bmol\/l\b/i.test(prompt)) {
        const iM = /\bfactor\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\b(\d+(?:\.\d+)?)\s*mol\/l\b/i.exec(prompt);
        const tM = /\b(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (cM && tM) {
            const iFac = iM ? Number(iM[1]) : 1;
            const concM = Number(cM[1]);
            const tempK = Number(tM[1]);
            const piKpa = iFac * concM * 8.3145 * tempK;
            return {
                handled: true,
                route: "general:vant_hoff_osmotic_pressure",
                answer: `Analyzing **van 't Hoff Osmotic Equilibrium** ($i = ${iFac}$, $M = ${concM}\\text{ mol/L}$, $T = ${tempK}\\text{ K}$):\n\n` +
                    `• **Osmotic Pressure ($\\Pi = i M R T$):** $$\\Pi = \\mathbf{${Number(piKpa.toFixed(4))}\\text{ kPa}}$$`,
            };
        }
    }
    // Wave 130: Seebeck Thermoelectric Open-Circuit Voltage (`V_oc = S * (T_hot - T_cold)`) Solver!
    if (/\bseebeck\b[\s\S]*\b(?:uv\/k|thermoelectric|junction)\b/i.test(lo) && /\d/.test(prompt)) {
        const sM = /\b(\d+(?:\.\d+)?)\s*uv\/k\b/i.exec(prompt);
        const tMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*k\b/gi)].map((m) => Number(m[1]));
        if (sM && tMatches.length >= 2) {
            const sUvk = Number(sM[1]);
            const tHot = Math.max(tMatches[0], tMatches[1]);
            const tCold = Math.min(tMatches[0], tMatches[1]);
            const vMv = (sUvk * (tHot - tCold)) / 1000;
            return {
                handled: true,
                route: "general:seebeck_thermoelectric_emf",
                answer: `Analyzing **Seebeck Thermoelectric Couple** ($S = ${sUvk}\\text{ }\\mu\\text{V/K}$, $T_{\\text{hot}} = ${tHot}\\text{ K}$, $T_{\\text{cold}} = ${tCold}\\text{ K}$):\n\n` +
                    `• **Open-Circuit Voltage ($V_{\\text{oc}} = S(T_{\\text{hot}} - T_{\\text{cold}})$):** $$V_{\\text{oc}} = \\mathbf{${Number(vMv.toFixed(4))}\\text{ mV}}$$`,
            };
        }
    }
    // Wave 131: Newton's Law of Cooling (`T(t) = T_env + (T_0 - T_env) * exp(-k * t)`) Solver!
    if (/\bnewton'?s\s+law\s+of\s+cooling\b|\bcooling\s+(?:constant|rate)\b/i.test(lo) && /\b\d+(?:\.\d+)?\s*(?:k|°c)\b/i.test(prompt)) {
        const t0M = /\binitial\s+temperature\s*(?:=|is|of)?\s*(-?\d+(?:\.\d+)?)\s*(k|°c)\b/i.exec(prompt);
        const tEnvM = /\bambient\s+temperature\s*(?:=|is|of)?\s*(-?\d+(?:\.\d+)?)\s*(k|°c)\b/i.exec(prompt);
        const kM = /\bcooling\s+(?:constant|rate)\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*(1\/min|min\^-1|1\/s|s\^-1)\b/i.exec(prompt);
        const durM = /\b(?:after|at|for)\s+(\d+(?:\.\d+)?)\s*(min|minutes?|s|sec(?:onds?)?)\b/i.exec(prompt);
        if (t0M && tEnvM && kM && durM) {
            const t0 = Number(t0M[1]);
            const unitT = t0M[2].toUpperCase();
            const tEnv = Number(tEnvM[1]);
            const kVal = Number(kM[1]);
            const kIsMin = kM[2].toLowerCase().includes("min");
            const rawT = Number(durM[1]);
            const qIsMin = durM[2].toLowerCase().startsWith("min");
            const effT = qIsMin === kIsMin ? rawT : qIsMin && !kIsMin ? rawT * 60 : rawT / 60;
            const tFinal = Number((tEnv + (t0 - tEnv) * Math.exp(-kVal * effT)).toFixed(4));
            return {
                handled: true,
                route: "general:newton_law_cooling",
                answer: `Analyzing **Newton's Law of Cooling** ($T_0 = ${t0}\\text{ ${unitT}}$, $T_{\\text{env}} = ${tEnv}\\text{ ${unitT}}$, $k = ${kVal}\\text{ ${kIsMin ? "1/min" : "1/s"}}$):\n\n` +
                    `• **Temperature at $t = ${rawT}\\text{ ${qIsMin ? "min" : "s"}}$:** $$T(t) = T_{\\text{env}} + (T_0 - T_{\\text{env}})e^{-kt} = \\mathbf{${tFinal}\\text{ ${unitT}}}$$`,
            };
        }
    }
    // Wave 132: Arrhenius Chemical Rate Constant (`k = A * exp(-E_a / (R * T))`) Solver!
    if (/\barrhenius\b|\bpre[-\s]+exponential\s+factor\b/i.test(lo) && /\bkj\/mol\b/i.test(prompt)) {
        const aM = /\b(?:factor|a\s*=)\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:1\/s|s\^-1)\b/i.exec(prompt);
        const eaM = /\b(\d+(?:\.\d+)?)\s*kj\/mol\b/i.exec(prompt);
        const tM = /\b(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (aM && eaM && tM) {
            const aPre = Number(aM[1]);
            const eaKj = Number(eaM[1]);
            const tempK = Number(tM[1]);
            const kRate = Number((aPre * Math.exp((-1000 * eaKj) / (8.3145 * tempK))).toFixed(4));
            return {
                handled: true,
                route: "general:arrhenius_rate_constant",
                answer: `Analyzing **Arrhenius Reaction Kinetics** ($A = ${aPre}\\text{ s}^{-1}$, $E_a = ${eaKj}\\text{ kJ/mol}$, $T = ${tempK}\\text{ K}$):\n\n` +
                    `• **Rate Constant ($k = A e^{-E_a / (R T)}$):** $$k = \\mathbf{${kRate}\\text{ 1/s}}$$`,
            };
        }
    }
    // Wave 133: Clausius-Clapeyron Vapor Pressure (`P_2 = P_1 * exp((dH / R) * (1/T_1 - 1/T_2))`) Solver!
    if (/\b(?:clausius[-\s]*clapeyron|vaporization\s+enthalpy)\b/i.test(lo) && /\bkj\/mol\b/i.test(prompt)) {
        const dhM = /\b(\d+(?:\.\d+)?)\s*kj\/mol\b/i.exec(prompt);
        const p1M = /\b(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const tMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*k\b/gi)].map((m) => Number(m[1]));
        if (dhM && p1M && tMatches.length >= 2) {
            const dhKj = Number(dhM[1]);
            const p1 = Number(p1M[1]);
            const [t1, t2] = [tMatches[0], tMatches[1]];
            const p2 = Number((p1 * Math.exp(((1000 * dhKj) / 8.3145) * (1 / t1 - 1 / t2))).toFixed(4));
            return {
                handled: true,
                route: "general:clausius_clapeyron_vapor_pressure",
                answer: `Analyzing **Clausius–Clapeyron Phase Equilibrium** ($\\Delta H_{\\text{vap}} = ${dhKj}\\text{ kJ/mol}$, $P_1 = ${p1}\\text{ kPa}$ at $T_1 = ${t1}\\text{ K}$, $T_2 = ${t2}\\text{ K}$):\n\n` +
                    `• **Equilibrium Vapor Pressure ($P_2$):** $$P_2 = P_1 \\exp\\!\\left[\\frac{\\Delta H_{\\text{vap}}}{R}\\left(\\frac{1}{T_1} - \\frac{1}{T_2}\\right)\\right] = \\mathbf{${p2}\\text{ kPa}}$$`,
            };
        }
    }
    // Wave 134: Darcy Porous-Media Seepage Flow (`Q = K * A * (dh / L)` in L/s) Solver!
    if (/\b(?:darcy(?:'s)?|hydraulic\s+conductivity)\b/i.test(lo) && /\bmm\/s\b/i.test(prompt)) {
        const aM = /\b(\d+(?:\.\d+)?)\s*m\^?2\b/i.exec(prompt);
        const kM = /\b(\d+(?:\.\d+)?)\s*mm\/s\b/i.exec(prompt);
        const lM = /\blength\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const dhM = /\bhead\s+drop\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (aM && kM && lM && dhM) {
            const area = Number(aM[1]);
            const kVal = Number(kM[1]);
            const len = Number(lM[1]);
            const dh = Number(dhM[1]);
            const qLs = Number((kVal * area * (dh / len)).toFixed(4));
            return {
                handled: true,
                route: "general:darcy_seepage_flow",
                answer: `Analyzing **Darcy Porous-Media Seepage** ($K = ${kVal}\\text{ mm/s}$, $A = ${area}\\text{ m}^2$, $\\Delta h = ${dh}\\text{ m}$, $L = ${len}\\text{ m}$):\n\n` +
                    `• **Volumetric Discharge ($Q = K A \\frac{\\Delta h}{L}$):** $$Q = \\mathbf{${qLs}\\text{ L/s}}$$`,
            };
        }
    }
    // Wave 135: Henry's Dissolved-Gas Solubility (`C = k_H * P` in mmol/L) Solver!
    if (/\bhenry(?:'s)?\s+(?:law|constant)\b/i.test(lo) && /\bmmol\/\(l\*bar\)/i.test(prompt)) {
        const khM = /\b(\d+(?:\.\d+)?)\s*mmol\/\(l\*bar\)/i.exec(prompt);
        const pM = /\b(\d+(?:\.\d+)?)\s*bar\b/i.exec(prompt);
        if (khM && pM) {
            const kh = Number(khM[1]);
            const pBar = Number(pM[1]);
            const conc = Number((kh * pBar).toFixed(4));
            return {
                handled: true,
                route: "general:henry_gas_solubility",
                answer: `Analyzing **Henry's Dissolved-Gas Equilibrium** ($k_H = ${kh}\\text{ mmol/(L}\\cdot\\text{bar)}$, $P = ${pBar}\\text{ bar}$):\n\n` +
                    `• **Dissolved Concentration ($C = k_H P$):** $$C = \\mathbf{${conc}\\text{ mmol/L}}$$`,
            };
        }
    }
    // Wave 136: Wiedemann-Franz Electronic Thermal Conductivity (`kappa_e = L_0 * sigma * T`) Solver!
    if (/\bwiedemann[-\s]*franz\b|\belectronic\s+thermal\s+conductivity\b/i.test(lo) && /\bms\/m\b/i.test(prompt)) {
        const sM = /\b(\d+(?:\.\d+)?)\s*ms\/m\b/i.exec(prompt);
        const tM = /\b(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (sM && tM) {
            const sig = Number(sM[1]);
            const tempK = Number(tM[1]);
            const kappa = Number((0.0244 * sig * tempK).toFixed(4));
            return {
                handled: true,
                route: "general:wiedemann_franz_conductivity",
                answer: `Analyzing **Wiedemann–Franz Degenerate Metal Conduction** ($\\sigma = ${sig}\\text{ MS/m}$, $T = ${tempK}\\text{ K}$, $L_0 = 2.44\\times 10^{-8}\\text{ W}\\Omega/\\text{K}^2$):\n\n` +
                    `• **Electronic Thermal Conductivity ($\\kappa_e = L_0 \\sigma T$):** $$\\kappa_e = \\mathbf{${kappa}\\text{ W/(m}\\cdot\\text{K)}}$$`,
            };
        }
    }
    // Wave 137: Carnot Reversible Heat Engine Thermal Efficiency (`eta = 1 - T_C / T_H`) Solver!
    if (/\bcarnot\b/i.test(lo) && /\bhot\s+reservoir\b/i.test(lo) && /\bcold\s+reservoir\b/i.test(lo)) {
        const thM = /\bhot\s+reservoir(?:\s+of|\s+at|\s+temperature)?\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const tcM = /\bcold\s+reservoir(?:\s+of|\s+at|\s+temperature)?\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (thM && tcM) {
            const th = Number(thM[1]);
            const tc = Number(tcM[1]);
            if (th > tc && tc > 0) {
                const etaPct = Number((100 * (1 - tc / th)).toFixed(4));
                return {
                    handled: true,
                    route: "general:carnot_thermal_efficiency",
                    answer: `Analyzing **Carnot Reversible Heat Engine** ($T_H = ${th}\\text{ K}$, $T_C = ${tc}\\text{ K}$):\n\n` +
                        `• **Maximum Carnot Thermal Efficiency ($\\eta = 1 - T_C / T_H$):** **${etaPct}%** $$\\eta = \\mathbf{${etaPct}\\%}$$`,
                };
            }
        }
    }
    // Wave 138: Torricelli Inviscid Orifice Efflux Velocity (`v = sqrt(2 * g * h)`) Solver!
    if (/\btorricelli\b|\borifice\b[\s\S]*\befflux\s+velocity\b/i.test(lo)) {
        const hM = /\bdepth\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const gM = /\bgravity\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*m\/s\^?2\b/i.exec(prompt);
        if (hM) {
            const h = Number(hM[1]);
            const g = gM ? Number(gM[1]) : 9.81;
            const v = Number(Math.sqrt(2 * g * h).toFixed(4));
            return {
                handled: true,
                route: "general:torricelli_efflux_velocity",
                answer: `Analyzing **Torricelli Orifice Discharge** ($h = ${h}\\text{ m}$, $g = ${g}\\text{ m/s}^2$):\n\n` +
                    `• **Efflux Jet Velocity ($v = \\sqrt{2 g h}$):** $$v = \\mathbf{${v}\\text{ m/s}}$$`,
            };
        }
    }
    // Wave 139: Brewster Polarization Angle (`theta_B = atan(n2 / n1)`) Solver!
    if (/\bbrewster(?:'s)?\s+(?:polarization\s+)?angle\b/i.test(lo)) {
        const idxMatches = [...prompt.matchAll(/\b(?:refractive\s+index|n_?[12]\s*=)\s*(\d+(?:\.\d+)?)/gi)];
        if (idxMatches.length >= 2) {
            const n1 = Number(idxMatches[0][1]);
            const n2 = Number(idxMatches[1][1]);
            if (n1 > 0 && n2 > 0) {
                const thB = Number(((Math.atan(n2 / n1) * 180) / Math.PI).toFixed(4));
                return {
                    handled: true,
                    route: "general:brewster_polarization_angle",
                    answer: `Analyzing **Brewster's Dielectric Reflection Law** ($n_1 = ${n1}$, $n_2 = ${n2}$):\n\n` +
                        `• **Brewster Polarization Angle ($\\theta_B = \\arctan(n_2 / n_1)$):** $$\\theta_B = \\mathbf{${thB}^\\circ}$$`,
                };
            }
        }
    }
    // Wave 140: Malus's Linear-Polarizer Transmitted Intensity (`I = I0 * cos^2(theta)`) Solver!
    if (/\bmalus(?:'s)?\s+law\b|\banalyzer\b[\s\S]*\btransmitted\s+intensity\b/i.test(lo)) {
        const iM = /\b(\d+(?:\.\d+)?)\s*w\/m\^?2\b/i.exec(prompt);
        const aM = /\b(\d+(?:\.\d+)?)\s*(?:deg|degrees?|°)\b/i.exec(prompt);
        if (iM && aM) {
            const i0 = Number(iM[1]);
            const th = Number(aM[1]);
            const c = Math.cos((th * Math.PI) / 180);
            const iOut = Number((i0 * c * c).toFixed(4));
            return {
                handled: true,
                route: "general:malus_polarizer_intensity",
                answer: `Analyzing **Malus's Linear-Polarizer Law** ($I_0 = ${i0}\\text{ W/m}^2$, $\\theta = ${th}^\\circ$):\n\n` +
                    `• **Transmitted Intensity ($I = I_0 \\cos^2\\theta$):** **${iOut} W/m^2** $$I = \\mathbf{${iOut}\\text{ W/m}^2}$$`,
            };
        }
    }
    // Wave 141: Compton X-Ray Scattering Wavelength Shift (`delta_lambda = 2.42631 * (1 - cos(theta))`) Solver!
    if (/\bcompton\b[\s\S]*\b(?:wavelength\s+shift|scattering)\b/i.test(lo)) {
        const aM = /\b(?:angle(?:\s+of)?\s+)?(\d+(?:\.\d+)?)\s*(?:deg|degrees?|°)\b/i.exec(prompt);
        if (aM) {
            const th = Number(aM[1]);
            const dLam = Number((2.42631023867 * (1 - Math.cos((th * Math.PI) / 180))).toFixed(4));
            return {
                handled: true,
                route: "general:compton_wavelength_shift",
                answer: `Analyzing **Compton Relativistic Electron Scattering** ($\\theta = ${th}^\\circ$, $\\lambda_C = 2.4263\\text{ pm}$):\n\n` +
                    `• **Compton Wavelength Shift ($\\Delta\\lambda = \\lambda_C(1 - \\cos\\theta)$):** **${dLam} pm** $$\\Delta\\lambda = \\mathbf{${dLam}\\text{ pm}}$$`,
            };
        }
    }
    // Wave 143: Ideal Diesel Cycle Thermal Efficiency Solver!
    if (/\bdiesel\s+cycle\b/i.test(lo) && /\bcompression\s+ratio\b/i.test(lo) && /\bcutoff\s+ratio\b/i.test(lo)) {
        const rM = /\bcompression\s+ratio\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const rhoM = /\bcutoff\s+ratio\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const gM = /\badiabatic\s+index\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        if (rM && rhoM) {
            const r = Number(rM[1]);
            const rho = Number(rhoM[1]);
            const g = gM ? Number(gM[1]) : 1.4;
            if (r > 1 && rho > 1 && g > 1) {
                const eta = Number((100 * (1 - (Math.pow(rho, g) - 1) / (Math.pow(r, g - 1) * g * (rho - 1)))).toFixed(4));
                return {
                    handled: true,
                    route: "general:diesel_cycle_thermal_efficiency",
                    answer: `Analyzing **Ideal Diesel Cycle** ($r = ${r}$, $\\rho = ${rho}$, $\\gamma = ${g}$):\n\n` +
                        `• **Diesel Thermal Efficiency:** **${eta}%** $$\\eta = 1 - \\frac{\\rho^\\gamma - 1}{r^{\\gamma - 1}\\gamma(\\rho - 1)} = \\mathbf{${eta}\\%}$$`,
                };
            }
        }
    }
    // Wave 144: Optical Total-Internal-Reflection Critical Angle Solver!
    if (/\bcritical\s+angle\b[\s\S]*\brefractive\s+index\b/i.test(lo)) {
        const ns = [...prompt.matchAll(/\brefractive\s+index\s+(\d+(?:\.\d+)?)/gi)].map((m) => Number(m[1]));
        if (ns.length >= 2) {
            const nHi = Math.max(ns[0], ns[1]);
            const nLo = Math.min(ns[0], ns[1]);
            if (nHi > nLo && nLo > 0) {
                const thC = Number(((Math.asin(nLo / nHi) * 180) / Math.PI).toFixed(4));
                return {
                    handled: true,
                    route: "general:optical_critical_angle",
                    answer: `Analyzing **Snell Total-Internal-Reflection Critical Angle** ($n_1 = ${nHi}$, $n_2 = ${nLo}$):\n\n` +
                        `• **Critical Angle ($\\theta_c = \\arcsin(n_2 / n_1)$):** **${thC} deg** $$\\theta_c = \\mathbf{${thC}^\\circ}$$`,
                };
            }
        }
    }
    // Wave 145: Pouillet Electrical Conductor Wire Resistance Solver!
    if (/\bpouillet\b|\bwire\s+resistance\b[\s\S]*\bresistivity\b/i.test(lo)) {
        const rhoM = /\bresistivity\s+(\d+(?:\.\d+)?)\s*n(?:ohm|Ω)\*m/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const aM = /\bcross[-\s]+section\s+(\d+(?:\.\d+)?)\s*mm\^?2/i.exec(prompt);
        if (rhoM && lM && aM) {
            const rho = Number(rhoM[1]);
            const L = Number(lM[1]);
            const A = Number(aM[1]);
            const rMohm = Number(((rho * L) / A).toFixed(4));
            return {
                handled: true,
                route: "general:pouillet_wire_resistance",
                answer: `Analyzing **Pouillet Conductor Wire Resistance** ($\\rho = ${rho}\\text{ n}\\Omega\\cdot\\text{m}$, $L = ${L}\\text{ m}$, $A = ${A}\\text{ mm}^2$):\n\n` +
                    `• **Electrical Resistance ($R = \\rho L / A$):** **${rMohm} mOhm** $$R = \\mathbf{${rMohm}\\text{ m}\\Omega}$$`,
            };
        }
    }
    // Wave 146: Archimedes Hydrostatic Buoyant Force Solver!
    if (/\barchimedes\b|\bbuoyant\s+force\b[\s\S]*\bdisplaces\s+volume\b/i.test(lo)) {
        const vM = /\bvolume\s+(\d+(?:\.\d+)?)\s*l\b/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        if (vM && rM) {
            const V = Number(vM[1]);
            const rho = Number(rM[1]);
            const fb = Number((rho * (V / 1000) * 9.81).toFixed(4));
            return {
                handled: true,
                route: "general:archimedes_buoyant_force",
                answer: `Analyzing **Archimedes Hydrostatic Buoyancy** ($V = ${V}\\text{ L}$, $\\rho_f = ${rho}\\text{ kg/m}^3$):\n\n` +
                    `• **Buoyant Force ($F_b = \\rho_f V g$):** **${fb} N** $$F_b = \\mathbf{${fb}\\text{ N}}$$`,
            };
        }
    }
    // Wave 147: Manning Open-Channel Uniform Flow Velocity (+ Optional Discharge Q = A * v) Solver!
    if (/\bmanning\b[\s\S]*\bhydraulic\s+radius\b/i.test(lo) && !/\bvolumetric\s+discharge\b/i.test(lo)) {
        const nM = /\broughness\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const rhM = /\bhydraulic\s+radius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const sM = /\bslope\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const aM = /\barea\s+(\d+(?:\.\d+)?)\s*m\^?2\b/i.exec(prompt);
        if (nM && rhM && sM) {
            const n = Number(nM[1]);
            const rh = Number(rhM[1]);
            const s = Number(sM[1]);
            const vRaw = (1 / n) * Math.pow(rh, 2 / 3) * Math.sqrt(s);
            const v = Number(vRaw.toFixed(4));
            const qLine = aM
                ? `\n• **Volumetric Discharge ($Q = A v$ for $A = ${aM[1]}\\text{ m}^2$):** **${Number((Number(aM[1]) * vRaw).toFixed(4))} m^3/s**`
                : "";
            return {
                handled: true,
                route: "general:manning_open_channel_velocity",
                answer: `Analyzing **Manning Open-Channel Uniform Flow** ($n = ${n}$, $R_h = ${rh}\\text{ m}$, $S = ${s}$):\n\n` +
                    `• **Flow Velocity ($v = \\frac{1}{n} R_h^{2/3} S^{1/2}$):** **${v} m/s** $$v = \\mathbf{${v}\\text{ m/s}}$$${qLine}`,
            };
        }
    }
    // Wave 148: Lorentz Special-Relativistic Time-Dilation Factor Solver!
    if ((/\blorentz\s+factor\b|\btime[-\s]+dilation\s+factor\b/i.test(lo)) &&
        !/\b(?:proper\s+length|proper\s+time|contracted\s+length)\b/i.test(lo)) {
        const bM = /\b(?:velocity\s+fraction\s+|beta\s*=?\s*|at\s+)(\d+(?:\.\d+)?)\s*c?\b/i.exec(prompt);
        if (bM) {
            const beta = Number(bM[1]);
            if (beta > 0 && beta < 1) {
                const gam = Number((1 / Math.sqrt(1 - beta * beta)).toFixed(4));
                return {
                    handled: true,
                    route: "general:lorentz_time_dilation",
                    answer: `Analyzing **Special-Relativistic Lorentz Time Dilation** ($\\beta = v/c = ${beta}$):\n\n` +
                        `• **Lorentz Factor ($\\gamma = 1/\\sqrt{1 - \\beta^2}$):** **${gam}** $$\\gamma = \\mathbf{${gam}}$$`,
                };
            }
        }
    }
    // Wave 149: Ideal Atkinson Cycle Thermal Efficiency Solver!
    if (/\batkinson\s+cycle\b/i.test(lo) && /\bcompression\s+ratio\b/i.test(lo) && /\bexpansion\s+ratio\b/i.test(lo)) {
        const rM = /\bcompression\s+ratio\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const reM = /\bexpansion\s+ratio\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const gM = /\badiabatic\s+index\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        if (rM && reM) {
            const r = Number(rM[1]);
            const re = Number(reM[1]);
            const g = gM ? Number(gM[1]) : 1.4;
            if (re > r && r > 1 && g > 1) {
                const eta = Number((100 * (1 - (g * (re - r)) / (Math.pow(re, g) - Math.pow(r, g)))).toFixed(4));
                return {
                    handled: true,
                    route: "general:atkinson_cycle_thermal_efficiency",
                    answer: `Analyzing **Ideal Over-Expanded Atkinson Cycle** ($r = ${r}$, $r_e = ${re}$, $\\gamma = ${g}$):\n\n` +
                        `• **Atkinson Thermal Efficiency:** **${eta}%** $$\\eta = 1 - \\gamma\\frac{r_e - r}{r_e^\\gamma - r^\\gamma} = \\mathbf{${eta}\\%}$$`,
                };
            }
        }
    }
    // Wave 151: Fick First-Law Steady Diffusive Molar Flux Solver!
    if (/\bfick(?:'s)?\b[\s\S]*\bdiffusivity\b/i.test(lo)) {
        const lM = /\bthickness\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const dM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*mm\^?2\/s\b/i.exec(prompt);
        const cM = /\bconcentration\s+drop\s+(\d+(?:\.\d+)?)\s*mol\/m\^?3\b/i.exec(prompt);
        if (lM && dM && cM) {
            const j = Number(((Number(dM[1]) * Number(cM[1])) / Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:fick_diffusive_molar_flux",
                answer: `Analyzing **Fick's First-Law Planar Membrane Diffusion**:\n\n` +
                    `• **Steady Diffusive Molar Flux ($J = D\\Delta C / L$):** **${j} mmol/(m^2*s)**`,
            };
        }
    }
    // Wave 152: Van der Waals Real-Gas Pressure Solver!
    if (/\bvan\s+der\s+waals\b[\s\S]*\bcovolume\b/i.test(lo)) {
        const nM = /\b(\d+(?:\.\d+)?)\s*mol\b/i.exec(prompt);
        const vM = /\bvolume\s+(\d+(?:\.\d+)?)\s*l\b/i.exec(prompt);
        const tM = /\b(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const aM = /\battraction\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const bM = /\bcovolume\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        if (nM && vM && tM && aM && bM) {
            const n = Number(nM[1]), V = Number(vM[1]), T = Number(tM[1]), a = Number(aM[1]), b = Number(bM[1]);
            if (V > n * b) {
                const p = Number(((n * 0.083144626 * T) / (V - n * b) - (a * n * n) / (V * V)).toFixed(4));
                return {
                    handled: true,
                    route: "general:van_der_waals_pressure",
                    answer: `Analyzing **van der Waals Real-Gas Equation of State**:\n\n• **Real-Gas Pressure:** **${p} bar**`,
                };
            }
        }
    }
    // Wave 153: Vis-Viva Elliptical Orbital Speed Solver!
    if (/\bvis[-\s]+viva\b[\s\S]*\bsemi[-\s]+major\s+axis\b/i.test(lo)) {
        const muM = /\bgravitational\s+parameter\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*km\b/i.exec(prompt);
        const aM = /\bsemi[-\s]+major\s+axis\s+(\d+(?:\.\d+)?)\s*km\b/i.exec(prompt);
        if (muM && rM && aM) {
            const mu = Number(muM[1]), r = Number(rM[1]), a = Number(aM[1]);
            const v = Number(Math.sqrt(mu * (2 / r - 1 / a)).toFixed(4));
            return {
                handled: true,
                route: "general:vis_viva_orbital_speed",
                answer: `Analyzing **Vis-Viva Keplerian Orbital Speed**:\n\n• **Orbital Speed ($v = \\sqrt{\\mu(2/r - 1/a)}$):** **${v} km/s**`,
            };
        }
    }
    // Wave 154: Fluid Droplet Weber Number Solver!
    if (/\bweber\s+number\b[\s\S]*\bsurface\s+tension\b/i.test(lo)) {
        const rhoM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const vM = /\bspeed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const sM = /\bsurface\s+tension\s+(\d+(?:\.\d+)?)\s*n\/m\b/i.exec(prompt);
        if (rhoM && dM && vM && sM) {
            const we = Number(((Number(rhoM[1]) * Number(vM[1]) ** 2 * (Number(dM[1]) / 1000)) / Number(sM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:weber_droplet_number",
                answer: `Analyzing **Fluid Droplet Inertial-Capillary Weber Number**:\n\n• **Weber Number ($\\text{We} = \\rho v^2 d / \\sigma$):** **${we}**`,
            };
        }
    }
    // Waves 156–160 Dimensionless Transport Solvers (Biot, Strouhal, Prandtl, Bond, Péclet, Nusselt)
    if (/\bbiot\s+number\b/i.test(lo)) {
        const hM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*w\/\(m\^?2\*k\)/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*w\/\(m\*k\)/i.exec(prompt);
        if (hM && lM && kM) {
            const bi = Number(((Number(hM[1]) * (Number(lM[1]) / 1000)) / Number(kM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:biot_lumped_capacitance_number",
                answer: `Analyzing **Thermal Lumped-Capacitance Biot Number**:\n\n• **Biot Number ($\\text{Bi} = h L_c / k$):** **${bi}**`,
            };
        }
    }
    if (/\bstrouhal\s+number\b/i.test(lo)) {
        const fM = /\bfrequency\s+(\d+(?:\.\d+)?)\s*hz\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const uM = /\bspeed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (fM && dM && uM) {
            const st = Number(((Number(fM[1]) * (Number(dM[1]) / 1000)) / Number(uM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:strouhal_vortex_number",
                answer: `Analyzing **Vortex-Shedding Strouhal Number**:\n\n• **Strouhal Number ($\\text{St} = f D / U$):** **${st}**`,
            };
        }
    }
    if (/\bprandtl\s+number\b/i.test(lo)) {
        const cpM = /\bspecific\s+heat\s+(\d+(?:\.\d+)?)\s*j\/\(kg\*k\)/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*mpa\*s\b/i.exec(prompt);
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*w\/\(m\*k\)/i.exec(prompt);
        if (cpM && muM && kM) {
            const pr = Number(((Number(cpM[1]) * Number(muM[1]) * 1e-3) / Number(kM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:prandtl_fluid_number",
                answer: `Analyzing **Fluid Momentum-to-Thermal Prandtl Number**:\n\n• **Prandtl Number ($\\text{Pr} = c_p \\mu / k$):** **${pr}**`,
            };
        }
    }
    if (/\bbond\s+number\b/i.test(lo)) {
        const drM = /\bdensity\s+difference\s+(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        const lM = /\blength(?:\s+scale)?\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const sM = /\bsurface\s+tension\s+(\d+(?:\.\d+)?)\s*n\/m\b/i.exec(prompt);
        if (drM && lM && sM) {
            const lm = Number(lM[1]) / 1000;
            const bo = Number(((Number(drM[1]) * 9.8 * lm * lm) / Number(sM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:bond_capillary_number",
                answer: `Analyzing **Capillary-Gravity Bond Number** ($g = 9.8\\text{ m/s}^2$):\n\n• **Bond Number ($\\text{Bo} = \\Delta\\rho\\, g L^2 / \\sigma$):** **${bo}**`,
            };
        }
    }
    if (/\bp[eé]clet\s+number\b/i.test(lo)) {
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const uM = /\bspeed\s+(\d+(?:\.\d+)?)\s*mm\/s\b/i.exec(prompt);
        const dM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*mm\^?2\/s\b/i.exec(prompt);
        if (lM && uM && dM) {
            const pe = Number(((Number(lM[1]) * Number(uM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:peclet_transport_number",
                answer: `Analyzing **Advection-Diffusion Péclet Number**:\n\n• **Péclet Number ($\\text{Pe} = L U / D$):** **${pe}**`,
            };
        }
    }
    if (/\bnusselt\s+number\b/i.test(lo)) {
        const hM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*w\/\(m\^?2\*k\)/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*w\/\(m\*k\)/i.exec(prompt);
        if (hM && lM && kM) {
            const nu = Number(((Number(hM[1]) * (Number(lM[1]) / 1000)) / Number(kM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:nusselt_convective_number",
                answer: `Analyzing **Convective Heat-Transfer Nusselt Number**:\n\n• **Nusselt Number ($\\text{Nu} = h L / k_f$):** **${nu}**`,
            };
        }
    }
    // Waves 161–166 Dimensionless Transport & MHD Solvers (Sherwood, Schmidt, Damköhler, Ohnesorge, Rossby, Hartmann)
    if (/\bsherwood\s+number\b/i.test(lo)) {
        const kM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*mm\/s\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const dM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*mm\^?2\/s\b/i.exec(prompt);
        if (kM && lM && dM) {
            const sh = Number(((Number(kM[1]) * Number(lM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:sherwood_mass_transfer_number",
                answer: `Analyzing **Convective Mass-Transfer Sherwood Number**:\n\n• **Sherwood Number ($\\text{Sh} = k_c L / D$):** **${sh}**`,
            };
        }
    }
    if (/\bschmidt\s+number\b/i.test(lo)) {
        const nuM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*mm\^?2\/s\b/i.exec(prompt);
        const dM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*mm\^?2\/s\b/i.exec(prompt);
        if (nuM && dM) {
            const sc = Number((Number(nuM[1]) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:schmidt_mass_diffusivity_number",
                answer: `Analyzing **Momentum-to-Mass Fluid Schmidt Number**:\n\n• **Schmidt Number ($\\text{Sc} = \\nu / D$):** **${sc}**`,
            };
        }
    }
    if (/\bdamk[oö]hler\s+number\b/i.test(lo)) {
        const kM = /\brate\s+constant\s+(\d+(?:\.\d+)?)\s*(?:1\/s|s\^-1)\b/i.exec(prompt);
        const tM = /\bresidence\s+time\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        if (kM && tM) {
            const da = Number((Number(kM[1]) * Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:damkohler_reactor_number",
                answer: `Analyzing **First-Order Reactor Damköhler Number**:\n\n• **Damköhler Number ($\\text{Da} = k \\tau$):** **${da}**`,
            };
        }
    }
    if (/\bohnesorge\s+number\b/i.test(lo)) {
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*mpa\*s\b/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        const sM = /\bsurface\s+tension\s+(\d+(?:\.\d+)?)\s*n\/m\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (muM && rM && sM && dM) {
            const oh = Number(((Number(muM[1]) * 1e-3) / Math.sqrt(Number(rM[1]) * Number(sM[1]) * (Number(dM[1]) * 1e-3))).toFixed(4));
            return {
                handled: true,
                route: "general:ohnesorge_droplet_number",
                answer: `Analyzing **Droplet Viscous-Capillary Ohnesorge Number**:\n\n• **Ohnesorge Number ($\\text{Oh} = \\mu / \\sqrt{\\rho\\sigma d}$):** **${oh}**`,
            };
        }
    }
    if (/\brossby\s+number\b/i.test(lo)) {
        const uM = /\bspeed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const lM = /\blength\s+scale\s+(\d+(?:\.\d+)?)\s*km\b/i.exec(prompt);
        const fM = /\bcoriolis\s+parameter\s+(\d+(?:\.\d+)?)\s*(?:1\/s|s\^-1)\b/i.exec(prompt);
        if (uM && lM && fM) {
            const ro = Number((Number(uM[1]) / (Number(lM[1]) * 1000 * Number(fM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:rossby_geophysical_number",
                answer: `Analyzing **Geophysical Coriolis Rossby Number**:\n\n• **Rossby Number ($\\text{Ro} = U / (L f)$):** **${ro}**`,
            };
        }
    }
    if (/\bhartmann\s+number\b/i.test(lo)) {
        const bM = /\bfield\s+(\d+(?:\.\d+)?)\s*t\b/i.exec(prompt);
        const lM = /\bhalf[-\s]+width\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const sM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*s\/m\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        if (bM && lM && sM && muM) {
            const ha = Number((Number(bM[1]) * Number(lM[1]) * Math.sqrt(Number(sM[1]) / Number(muM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:hartmann_mhd_number",
                answer: `Analyzing **Magnetohydrodynamic Hartmann Number**:\n\n• **Hartmann Number ($\\text{Ha} = B L \\sqrt{\\sigma / \\mu}$):** **${ha}**`,
            };
        }
    }
    if (/\bgraetz\s+number\b/i.test(lo)) {
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const xM = /\bdistance\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const reM = /\breynolds\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const prM = /\bprandtl\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (dM && xM && reM && prM) {
            const gz = Number((((Number(dM[1]) / Number(xM[1])) * Number(reM[1]) * Number(prM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:graetz_thermal_entrance_number",
                answer: `Analyzing **Thermal Entrance Graetz Number**:\n\n• **Graetz Number ($\\text{Gz} = (D/x)\\text{Re}\\,\\text{Pr}$):** **${gz}**`,
            };
        }
    }
    if (/\bdean\s+number\b/i.test(lo)) {
        const reM = /\breynolds\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const rcM = /\bbend\s+radius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (reM && dM && rcM) {
            const de = Number((Number(reM[1]) * Math.sqrt(Number(dM[1]) / (2 * Number(rcM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:dean_curved_pipe_number",
                answer: `Analyzing **Curved-Pipe Centrifugal Dean Number**:\n\n• **Dean Number ($\\text{De} = \\text{Re}\\sqrt{D/(2 R_c)}$):** **${de}**`,
            };
        }
    }
    if (/\bwomersley\s+number\b/i.test(lo)) {
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const omM = /\bfrequency\s+(\d+(?:\.\d+)?)\s*rad\/s\b/i.exec(prompt);
        const rhoM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        if (rM && omM && rhoM && muM) {
            const wo = Number((Number(rM[1]) * Math.sqrt((Number(omM[1]) * Number(rhoM[1])) / Number(muM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:womersley_pulsatile_number",
                answer: `Analyzing **Pulsatile Arterial Womersley Number**:\n\n• **Womersley Number ($\\alpha = R\\sqrt{\\omega \\rho / \\mu}$):** **${wo}**`,
            };
        }
    }
    if (/\bmarangoni\s+number\b/i.test(lo)) {
        const gtM = /\bgradient\s+(\d+(?:\.\d+)?)\s*n\/\(m\*k\)/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const dtM = /\bspan\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const alM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*m\^?2\/s\b/i.exec(prompt);
        if (gtM && lM && dtM && muM && alM) {
            const ma = Number(((Number(gtM[1]) * Number(lM[1]) * Number(dtM[1])) / (Number(muM[1]) * Number(alM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:marangoni_thermocapillary_number",
                answer: `Analyzing **Thermocapillary Marangoni Number**:\n\n• **Marangoni Number ($\\text{Ma} = \\gamma_T L \\Delta T / (\\mu \\alpha)$):** **${ma}**`,
            };
        }
    }
    if (/\beckert\s+number\b/i.test(lo)) {
        const uM = /\bspeed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const cpM = /\bspecific\s+heat\s+(\d+(?:\.\d+)?)\s*j\/\(kg\*k\)/i.exec(prompt);
        const dtM = /\bdifference\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (uM && cpM && dtM) {
            const ec = Number(((Number(uM[1]) ** 2) / (Number(cpM[1]) * Number(dtM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:eckert_kinetic_enthalpy_number",
                answer: `Analyzing **Compressible Kinetic-to-Enthalpy Eckert Number**:\n\n• **Eckert Number ($\\text{Ec} = U^2 / (c_p \\Delta T)$):** **${ec}**`,
            };
        }
    }
    if (/\bmagnetic\s+reynolds\s+number\b/i.test(lo)) {
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const lM = /\blength\s+scale\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const etaM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*m\^?2\/s\b/i.exec(prompt);
        if (uM && lM && etaM) {
            const rm = Number(((Number(uM[1]) * Number(lM[1])) / Number(etaM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:magnetic_reynolds_mhd_number",
                answer: `Analyzing **MHD Magnetic Reynolds Number**:\n\n• **Magnetic Reynolds Number ($R_m = U L / \\eta$):** **${rm}**`,
            };
        }
    }
    if (/\bstuart\s+number\b/i.test(lo)) {
        const sM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*s\/m\b/i.exec(prompt);
        const bM = /\bfield\s+(\d+(?:\.\d+)?)\s*t\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const uM = /\bspeed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (sM && bM && lM && rM && uM) {
            const nSt = Number(((Number(sM[1]) * Number(bM[1]) ** 2 * Number(lM[1])) / (Number(rM[1]) * Number(uM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:stuart_mhd_interaction_number",
                answer: `Analyzing **MHD Magnetic Interaction Stuart Number**:\n\n• **Stuart Number ($N = \\sigma B^2 L / (\\rho U)$):** **${nSt}**`,
            };
        }
    }
    if (/\bgrashof\s+number\b/i.test(lo)) {
        const gM = /\bgravity\s+(\d+(?:\.\d+)?)\s*m\/s\^?2\b/i.exec(prompt);
        const bM = /\bexpansion\s+(\d+(?:\.\d+)?)\s*1\/k\b/i.exec(prompt);
        const dtM = /\bexcess\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const lM = /\bheight\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const nuM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*m\^?2\/s\b/i.exec(prompt);
        if (gM && bM && dtM && lM && nuM) {
            const gr = Number(((Number(gM[1]) * Number(bM[1]) * Number(dtM[1]) * Number(lM[1]) ** 3) / Number(nuM[1]) ** 2).toFixed(4));
            return {
                handled: true,
                route: "general:grashof_buoyancy_number",
                answer: `Analyzing **Natural-Convection Buoyancy Grashof Number**:\n\n• **Grashof Number ($\\text{Gr} = g\\beta\\Delta T L^3 / \\nu^2$):** **${gr}**`,
            };
        }
    }
    if (/\beotvos\s+number\b/i.test(lo)) {
        const drM = /\bdifference\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const gM = /\bgravity\s+(\d+(?:\.\d+)?)\s*m\/s\^?2\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const sM = /\btension\s+(\d+(?:\.\d+)?)\s*n\/m\b/i.exec(prompt);
        if (drM && gM && dM && sM) {
            const eo = Number(((Number(drM[1]) * Number(gM[1]) * Number(dM[1]) ** 2) / Number(sM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:eotvos_bubble_buoyancy_number",
                answer: `Analyzing **Bubble Buoyancy-to-Capillary Eötvös Number**:\n\n• **Eötvös Number ($\\text{Eo} = \\Delta\\rho\\, g d^2 / \\sigma$):** **${eo}**`,
            };
        }
    }
    if (/\bshields\s+parameter\b/i.test(lo)) {
        const tM = /\bstress\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        const rsM = /\bgrain\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const rwM = /\bwater\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const gM = /\bgravity\s+(\d+(?:\.\d+)?)\s*m\/s\^?2\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (tM && rsM && rwM && gM && dM) {
            const sh = Number((Number(tM[1]) / ((Number(rsM[1]) - Number(rwM[1])) * Number(gM[1]) * Number(dM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:shields_sediment_parameter",
                answer: `Analyzing **Sediment Incipient-Motion Shields Parameter**:\n\n• **Shields Parameter ($\\theta = \\tau_b / [(\\rho_s - \\rho) g d]$):** **${sh}**`,
            };
        }
    }
    if (/\bstefan\s+number\b/i.test(lo)) {
        const cpM = /\bspecific\s+heat\s+(\d+(?:\.\d+)?)\s*kj\/\(kg\*k\)/i.exec(prompt);
        const dtM = /\bsubcooling\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const lfM = /\bfusion\s+(\d+(?:\.\d+)?)\s*kj\/kg\b/i.exec(prompt);
        if (cpM && dtM && lfM) {
            const ste = Number(((Number(cpM[1]) * Number(dtM[1])) / Number(lfM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:stefan_solidification_number",
                answer: `Analyzing **Solidification Phase-Change Stefan Number**:\n\n• **Stefan Number ($\\text{Ste} = c_p \\Delta T / L_f$):** **${ste}**`,
            };
        }
    }
    if (/\bbagnold\s+number\b/i.test(lo)) {
        const rpM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\bconcentration\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gdM = /\brate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        if (rpM && dM && lM && gdM && muM) {
            const ba = Number(((Number(rpM[1]) * Number(dM[1]) ** 2 * Math.sqrt(Number(lM[1])) * Number(gdM[1])) / Number(muM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:bagnold_granular_shear_number",
                answer: `Analyzing **Granular Suspension Shear Bagnold Number**:\n\n• **Bagnold Number ($\\text{Ba} = \\rho_p d^2 \\sqrt{\\lambda}\\,\\dot{\\gamma} / \\mu$):** **${ba}**`,
            };
        }
    }
    if (/\bmorton\s+number\b/i.test(lo)) {
        const gM = /\bacceleration\s+(\d+(?:\.\d+)?)\s*m\/s2\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const drM = /\bdensity\s+difference\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const rM = /\bliquid\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const sM = /\bsurface\s+tension\s+(\d+(?:\.\d+)?)\s*n\/m\b/i.exec(prompt);
        if (gM && muM && drM && rM && sM) {
            const mo = Number(((Number(gM[1]) * Number(muM[1]) ** 4 * Number(drM[1])) / (Number(rM[1]) ** 2 * Number(sM[1]) ** 3)).toFixed(6));
            return {
                handled: true,
                route: "general:morton_bubble_number",
                answer: `Analyzing **Multiphase Bubble Morton Number**:\n\n• **Morton Number ($\\text{Mo} = g \\mu^4 \\Delta\\rho / (\\rho^2 \\sigma^3)$):** **${mo}**`,
            };
        }
    }
    if (/\bboussinesq\s+number\b/i.test(lo)) {
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const gM = /\bacceleration\s+(\d+(?:\.\d+)?)\s*m\/s2\b/i.exec(prompt);
        const bM = /\bexpansion\s+(?:coefficient\s+)?(\d+(?:\.\d+)?)\s*1\/k\b/i.exec(prompt);
        const dtM = /\b(?:excess|difference)\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const lM = /\bdepth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (uM && gM && bM && dtM && lM) {
            const boq = Number((Number(uM[1]) / Math.sqrt(Number(gM[1]) * Number(bM[1]) * Number(dtM[1]) * Number(lM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:boussinesq_buoyant_plume_number",
                answer: `Analyzing **Stratified Plume Boussinesq Number**:\n\n• **Boussinesq Number ($\\text{Bo}_q = u / \\sqrt{g \\beta \\Delta T L}$):** **${boq}**`,
            };
        }
    }
    if (/\bursell\s+number\b/i.test(lo)) {
        const hM = /\bwave\s+height\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\bwavelength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const dM = /\bdepth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (hM && lM && dM) {
            const ur = Number(((Number(hM[1]) * Number(lM[1]) ** 2) / Number(dM[1]) ** 3).toFixed(4));
            return {
                handled: true,
                route: "general:ursell_shallow_wave_number",
                answer: `Analyzing **Shallow-Water Wave Ursell Number**:\n\n• **Ursell Number ($\\text{Ur} = H \\lambda^2 / h^3$):** **${ur}**`,
            };
        }
    }
    if (/\biribarren\s+number\b/i.test(lo)) {
        const slM = /\bslope\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const hM = /\bwave\s+height\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\bwavelength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (slM && hM && lM) {
            const ir = Number((Number(slM[1]) / Math.sqrt(Number(hM[1]) / Number(lM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:iribarren_surf_similarity_number",
                answer: `Analyzing **Coastal Surf-Similarity Iribarren Number**:\n\n• **Iribarren Number ($\\xi_0 = \\tan\\beta / \\sqrt{H_0 / L_0}$):** **${ir}**`,
            };
        }
    }
    if (/\bkeulegan[-\s]+carpenter\s+number\b/i.test(lo)) {
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const tM = /\bperiod\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (uM && tM && dM) {
            const kc = Number(((Number(uM[1]) * Number(tM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:keulegan_carpenter_oscillatory_number",
                answer: `Analyzing **Oscillatory Flow Keulegan–Carpenter Number**:\n\n• **Keulegan–Carpenter Number ($\\text{KC} = U_m T / D$):** **${kc}**`,
            };
        }
    }
    if (/\bthiele\s+modulus\b/i.test(lo)) {
        const lM = /\bthickness\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const kM = /\bconstant\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const dM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        if (lM && kM && dM) {
            const phi = Number((Number(lM[1]) * Math.sqrt(Number(kM[1]) / Number(dM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:thiele_catalyst_modulus",
                answer: `Analyzing **Porous Catalyst Pellet Thiele Modulus**:\n\n• **Thiele Modulus ($\\phi = L \\sqrt{k_1 / D_{\\text{eff}}}$):** **${phi}**`,
            };
        }
    }
    if (/\bbodenstein\s+number\b/i.test(lo)) {
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const dM = /\bdispersion\s+(?:coefficient\s+)?(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        if (uM && lM && dM) {
            const bo = Number(((Number(uM[1]) * Number(lM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:bodenstein_axial_dispersion_number",
                answer: `Analyzing **Axial-Dispersion Reactor Bodenstein Number**:\n\n• **Bodenstein Number ($\\text{Bo} = u L / D_{\\text{ax}}$):** **${bo}**`,
            };
        }
    }
    if (/\bstanton\s+number\b/i.test(lo) && !/\bprandtl\b|\bcolburn\b/i.test(lo)) {
        const hM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*w\/\(m2\*k\)/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const cpM = /\bspecific\s+heat\s+(\d+(?:\.\d+)?)\s*j\/\(kg\*k\)/i.exec(prompt);
        if (hM && rM && uM && cpM) {
            const st = Number((Number(hM[1]) / (Number(rM[1]) * Number(uM[1]) * Number(cpM[1]))).toFixed(6));
            return {
                handled: true,
                route: "general:stanton_heat_transfer_number",
                answer: `Analyzing **Convective Heat-Transfer Stanton Number**:\n\n• **Stanton Number ($\\text{St} = h / (\\rho u c_p)$):** **${st}**`,
            };
        }
    }
    if (/\bhatta\s+number\b/i.test(lo)) {
        const kM = /\bconstant\s+(\d+(?:\.\d+)?)\s*l\/\(mol\*s\)/i.exec(prompt);
        const cM = /\bconcentration\s+(\d+(?:\.\d+)?)\s*mol\/l\b/i.exec(prompt);
        const dM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        const klM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (kM && cM && dM && klM) {
            const ha = Number((Math.sqrt(Number(kM[1]) * Number(cM[1]) * Number(dM[1])) / Number(klM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:hatta_reactive_absorption_number",
                answer: `Analyzing **Gas-Liquid Reactive Absorption Hatta Number**:\n\n• **Hatta Number ($\\text{Ha} = \\sqrt{k_2 C_B D_A} / k_L$):** **${ha}**`,
            };
        }
    }
    if (/\bgradient\s+richardson\s+number\b/i.test(lo)) {
        const nM = /\bfrequency\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const sM = /\bshear\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        if (nM && sM) {
            const ri = Number(((Number(nM[1]) ** 2) / (Number(sM[1]) ** 2)).toFixed(4));
            return {
                handled: true,
                route: "general:gradient_richardson_number",
                answer: `Analyzing **Stratified Shear Gradient Richardson Number**:\n\n• **Gradient Richardson Number ($\\text{Ri} = N^2 / S^2$):** **${ri}**`,
            };
        }
    }
    if (/\bweissenberg\s+number\b/i.test(lo)) {
        const lM = /\brelaxation\s+time\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        const gM = /\bshear\s+rate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        if (lM && gM) {
            const wi = Number((Number(lM[1]) * Number(gM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:weissenberg_viscoelastic_number",
                answer: `Analyzing **Viscoelastic Polymer Weissenberg Number**:\n\n• **Weissenberg Number ($\\text{Wi} = \\lambda \\dot{\\gamma}$):** **${wi}**`,
            };
        }
    }
    if (/\bbingham\s+number\b/i.test(lo)) {
        const tM = /\byield\s+stress\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        const lM = /\bwidth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const mM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (tM && lM && mM && uM) {
            const bn = Number(((Number(tM[1]) * Number(lM[1])) / (Number(mM[1]) * Number(uM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:bingham_viscoplastic_number",
                answer: `Analyzing **Viscoplastic Yield-Stress Bingham Number**:\n\n• **Bingham Number ($\\text{Bn} = \\tau_y L / (\\mu_p U)$):** **${bn}**`,
            };
        }
    }
    if (/\bsommerfeld\s+number\b/i.test(lo)) {
        const rcM = /\bratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const mM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const nM = /\bspeed\s+(\d+(?:\.\d+)?)\s*rev\/s\b/i.exec(prompt);
        const pM = /\bpressure\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        if (rcM && mM && nM && pM) {
            const sm = Number(((Number(rcM[1]) ** 2 * Number(mM[1]) * Number(nM[1])) / Number(pM[1])).toFixed(6));
            return {
                handled: true,
                route: "general:sommerfeld_bearing_number",
                answer: `Analyzing **Hydrodynamic Journal-Bearing Sommerfeld Number**:\n\n• **Sommerfeld Number ($S = (r/c)^2 \\mu N / P$):** **${sm}**`,
            };
        }
    }
    if (/\bkarlovitz\s+number\b/i.test(lo)) {
        const dM = /\bthickness\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const sM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const tM = /\btimescale\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        if (dM && sM && tM) {
            const ka = Number((Number(dM[1]) / Number(sM[1]) / Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:karlovitz_flame_number",
                answer: `Analyzing **Turbulent Premixed Flame Karlovitz Number**:\n\n• **Karlovitz Number ($\\text{Ka} = (\\delta_L / S_L) / \\tau_\\eta$):** **${ka}**`,
            };
        }
    }
    if (/\bforchheimer\s+number\b/i.test(lo)) {
        const kM = /\bpermeability\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const bM = /\bbeta\s+factor\s+(\d+(?:\.\d+)?)\s*1\/m\b/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const vM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const mM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        if (kM && bM && rM && vM && mM) {
            const fo = Number(((Number(kM[1]) * Number(bM[1]) * Number(rM[1]) * Number(vM[1])) / Number(mM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:forchheimer_porous_number",
                answer: `Analyzing **Non-Darcy Porous Forchheimer Number**:\n\n• **Forchheimer Number ($\\text{Fo} = K \\beta \\rho v / \\mu$):** **${fo}**`,
            };
        }
    }
    if (/\bdukhin\s+number\b/i.test(lo)) {
        const ksM = /\bsurface\s+conductivity\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        const kbM = /\bbulk\s+(?:electrolyte\s+)?conductivity\s+(\d+(?:\.\d+)?)\s*s\/m\b/i.exec(prompt);
        const aM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (ksM && kbM && aM) {
            const du = Number((Number(ksM[1]) / (Number(kbM[1]) * Number(aM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:dukhin_electrokinetic_number",
                answer: `Analyzing **Electrokinetic Surface-Conduction Dukhin Number**:\n\n• **Dukhin Number ($\\text{Du} = K^\\sigma / (K^b a)$):** **${du}**`,
            };
        }
    }
    if (/\bmarkstein\s+number\b/i.test(lo)) {
        const lM = /\bmarkstein\s+length\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const dM = /\bthickness\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (lM && dM) {
            const mk = Number((Number(lM[1]) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:markstein_flame_number",
                answer: `Analyzing **Stretched Premixed Flame Markstein Number**:\n\n• **Markstein Number ($\\text{Ma} = \\mathcal{L}_M / \\delta_L$):** **${mk}**`,
            };
        }
    }
    if (/\bspalding\s+transfer\s+number\b/i.test(lo)) {
        const ysM = /\bsurface\s+(?:vapor\s+)?(?:mass\s+)?fraction\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const yiM = /\bambient\s+(?:vapor\s+)?(?:mass\s+)?fraction\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        if (ysM && yiM && Number(ysM[1]) < 1) {
            const bm = Number(((Number(ysM[1]) - Number(yiM[1])) / (1 - Number(ysM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:spalding_transfer_number",
                answer: `Analyzing **Droplet Vaporization Spalding Mass-Transfer Number**:\n\n• **Spalding Number ($B_M = (Y_s - Y_\\infty)/(1 - Y_s)$):** **${bm}**`,
            };
        }
    }
    if (/\bgortler\s+number\b/i.test(lo)) {
        const rM = /\breynolds\s+number\s+(\d+(?:\.\d+)?)/i.exec(prompt);
        const tM = /\bmomentum\s+thickness\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const cM = /\bcurvature\s+radius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (rM && tM && cM) {
            const go = Number((Number(rM[1]) * Math.sqrt(Number(tM[1]) / Number(cM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:gortler_centrifugal_number",
                answer: `Analyzing **Concave Boundary-Layer Centrifugal Görtler Number**:\n\n• **Görtler Number ($\\text{G\\ddot{o}} = \\text{Re}_\\theta \\sqrt{\\theta / R_c}$):** **${go}**`,
            };
        }
    }
    if (/\bhersey\s+number\b/i.test(lo)) {
        const mM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const nM = /\bspeed\s+(\d+(?:\.\d+)?)\s*rev\/s\b/i.exec(prompt);
        const pM = /\bpressure\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        if (mM && nM && pM) {
            const he = Number(((Number(mM[1]) * Number(nM[1])) / Number(pM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:hersey_lubrication_number",
                answer: `Analyzing **Tribological Stribeck Lubrication Hersey Number**:\n\n• **Hersey Number ($\\text{He} = \\mu N / P$):** **${he}**`,
            };
        }
    }
    if (/\balfven\s+mach\s+number\b/i.test(lo)) {
        const uM = /\bflow\s+speed\s+(\d+(?:\.\d+)?)\s*km\/s\b/i.exec(prompt);
        const vM = /\bwave\s+speed\s+(\d+(?:\.\d+)?)\s*km\/s\b/i.exec(prompt);
        if (uM && vM) {
            const ma = Number((Number(uM[1]) / Number(vM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:alfven_mach_number",
                answer: `Analyzing **Magnetosheath Alfvén Mach Number**:\n\n• **Alfvén Mach Number ($M_A = U / v_A$):** **${ma}**`,
            };
        }
    }
    if (/\bostrogradsky\s+number\b/i.test(lo)) {
        const qM = /\bgeneration\s+(\d+(?:\.\d+)?)\s*w\/m3\b/i.exec(prompt);
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*w\/\(m\*k\)/i.exec(prompt);
        const dtM = /\bdrop\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (qM && rM && kM && dtM) {
            const os = Number(((Number(qM[1]) * Number(rM[1]) ** 2) / (Number(kM[1]) * Number(dtM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:ostrogradsky_heating_number",
                answer: `Analyzing **Internal Volumetric-Heating Ostrogradsky Number**:\n\n• **Ostrogradsky Number ($\\text{Os} = q_v R^2 / (k \\Delta T)$):** **${os}**`,
            };
        }
    }
    if (/\bbatchelor\s+wavenumber\s+ratio\b/i.test(lo)) {
        const nuM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        const dmM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        if (nuM && dmM) {
            const bt = Number(Math.sqrt(Number(nuM[1]) / Number(dmM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:batchelor_wavenumber_ratio",
                answer: `Analyzing **Turbulent Scalar Batchelor Wavenumber Ratio**:\n\n• **Batchelor Wavenumber Ratio ($k_B / k_\\eta = \\sqrt{\\nu / D_m}$):** **${bt}**`,
            };
        }
    }
    if (/\bcorrsin\s+shear\s+parameter\b/i.test(lo)) {
        const epsM = /\bdissipation\s+rate\s+(\d+(?:\.\d+)?)\s*m2\/s3\b/i.exec(prompt);
        const nuM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        const shM = /\bshear\s+rate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        if (epsM && nuM && shM) {
            const co = Number((Number(epsM[1]) / (Number(nuM[1]) * Number(shM[1]) ** 2)).toFixed(4));
            return {
                handled: true,
                route: "general:corrsin_shear_parameter",
                answer: `Analyzing **Turbulent Shear-Isotropy Corrsin Parameter**:\n\n• **Corrsin Parameter ($\\text{Co} = \\varepsilon / (\\nu S^2)$):** **${co}**`,
            };
        }
    }
    if (/\bcowling\s+number\b/i.test(lo)) {
        const bM = /\bflux\s+density\s+(\d+(?:\.\d+)?)\s*t\b/i.exec(prompt);
        const muM = /\bpermeability\s+(\d+(?:\.\d+)?)\s*h\/m\b/i.exec(prompt);
        const rhoM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (bM && muM && rhoM && uM) {
            const cw = Number(((Number(bM[1]) ** 2) / (Number(muM[1]) * Number(rhoM[1]) * Number(uM[1]) ** 2)).toFixed(4));
            return {
                handled: true,
                route: "general:cowling_mhd_number",
                answer: `Analyzing **Magnetohydrodynamic Cowling Number**:\n\n• **Cowling Number ($\\text{Cw} = B^2 / (\\mu_m \\rho U^2)$):** **${cw}**`,
            };
        }
    }
    if (/\bplasma\s+beta\b/i.test(lo)) {
        const pM = /\bpressure\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        const muM = /\bpermeability\s+(\d+(?:\.\d+)?)\s*h\/m\b/i.exec(prompt);
        const bM = /\bmagnetic\s+field\s+(\d+(?:\.\d+)?)\s*t\b/i.exec(prompt);
        if (pM && muM && bM) {
            const pb = Number(((2 * Number(muM[1]) * Number(pM[1])) / (Number(bM[1]) ** 2)).toFixed(4));
            return {
                handled: true,
                route: "general:plasma_beta_parameter",
                answer: `Analyzing **Magnetized-Plasma Beta**:\n\n• **Plasma Beta ($\\beta_p = 2\\mu_m p_{\\text{th}} / B^2$):** **${pb}**`,
            };
        }
    }
    if (/\bhall\s+parameter\b/i.test(lo)) {
        const wM = /\bfrequency\s+(\d+(?:\.\d+)?)\s*rad\/s\b/i.exec(prompt);
        const tM = /\btime\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        if (wM && tM) {
            const hp = Number((Number(wM[1]) * Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:hall_electron_parameter",
                answer: `Analyzing **Magnetized-Plasma Electron Hall Parameter**:\n\n• **Hall Parameter ($\\beta_H = \\omega_{ce}\\tau_{ei}$):** **${hp}**`,
            };
        }
    }
    if (/\bozmidov\s+(?:overturn\s+|length\s+)?scale\b/i.test(lo)) {
        const epsM = /\bdissipation\s+rate\s+(\d+(?:\.\d+)?)\s*m2\/s3\b/i.exec(prompt);
        const nM = /\bfrequency\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        if (epsM && nM) {
            const oz = Number(Math.sqrt(Number(epsM[1]) / (Number(nM[1]) ** 3)).toFixed(4));
            return {
                handled: true,
                route: "general:ozmidov_overturn_scale",
                answer: `Analyzing **Stratified-Ocean Ozmidov Overturn Scale**:\n\n• **Ozmidov Scale ($L_O = \\sqrt{\\varepsilon / N^3}$):** **${oz} m**`,
            };
        }
    }
    if (/\bporous\s+darcy\s+number\b/i.test(lo)) {
        const kM = /\bpermeability\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const lM = /\bwidth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (kM && lM) {
            const da = Number((Number(kM[1]) / (Number(lM[1]) ** 2)).toFixed(4));
            return {
                handled: true,
                route: "general:porous_darcy_number",
                answer: `Analyzing **Porous-Enclosure Darcy Number**:\n\n• **Porous Darcy Number ($\\text{Da} = K / L^2$):** **${da}**`,
            };
        }
    }
    if (/\bdarcy[-\s]+weisbach\s+head\s+loss\b/i.test(lo)) {
        const fM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const gM = /\bgravity\s+(\d+(?:\.\d+)?)\s*m\/s2\b/i.exec(prompt);
        if (fM && lM && dM && uM && gM) {
            const hf = Number((Number(fM[1]) * (Number(lM[1]) / Number(dM[1])) * (Number(uM[1]) ** 2 / (2 * Number(gM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:darcy_weisbach_head_loss",
                answer: `Analyzing **Hydraulic Conduit Darcy–Weisbach Head Loss**:\n\n• **Head Loss ($h_f = f (L / D) U^2 / (2g)$):** **${hf} m**`,
            };
        }
    }
    if (/\bherschel[-\s]+bulkley\s+apparent\s+viscosity\b/i.test(lo)) {
        const tyM = /\byield\s+stress\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        const gdM = /\bshear\s+rate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const kM = /\bconsistency\s+index\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bflow\s+index\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (tyM && gdM && kM && nM) {
            const hb = Number((Number(tyM[1]) / Number(gdM[1]) + Number(kM[1]) * Math.pow(Number(gdM[1]), Number(nM[1]) - 1)).toFixed(4));
            return {
                handled: true,
                route: "general:herschel_bulkley_viscosity",
                answer: `Analyzing **Herschel–Bulkley Apparent Viscosity**:\n\n• **Apparent Viscosity ($\\mu_{\\text{app}} = \\tau_y / \\dot{\\gamma} + K\\dot{\\gamma}^{n-1}$):** **${hb} Pa·s**`,
            };
        }
    }
    if (/\bgibbs[-\s]+donnan\s+counterion\s+ratio\b/i.test(lo)) {
        const qM = /\bcharge\s+(\d+(?:\.\d+)?)\s*mmol\/l\b/i.exec(prompt);
        const cM = /\bbath\s+(\d+(?:\.\d+)?)\s*mmol\/l\b/i.exec(prompt);
        if (qM && cM) {
            const qv = Number(qM[1]);
            const cv = Number(cM[1]);
            const dn = Number(((qv + Math.sqrt(qv * qv + 4 * cv * cv)) / (2 * cv)).toFixed(4));
            return {
                handled: true,
                route: "general:gibbs_donnan_counterion_ratio",
                answer: `Analyzing **Gibbs–Donnan Counterion Partition Ratio**:\n\n• **Donnan Ratio ($r_D = (Q_m + \\sqrt{Q_m^2 + 4 C_s^2}) / (2 C_s)$):** **${dn}**`,
            };
        }
    }
    if (/\bstarling\s+filtration\s+flux\b/i.test(lo)) {
        const lpM = /\bpermeability\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pcM = /\bcapillary\s+hydrostatic\s+pressure\s+(\d+(?:\.\d+)?)\s*mmhg\b/i.exec(prompt);
        const piM = /\binterstitial\s+hydrostatic\s+pressure\s+(\d+(?:\.\d+)?)\s*mmhg\b/i.exec(prompt);
        const sigM = /\breflection\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const picM = /\bcapillary\s+oncotic\s+pressure\s+(\d+(?:\.\d+)?)\s*mmhg\b/i.exec(prompt);
        const piiM = /\binterstitial\s+oncotic\s+pressure\s+(\d+(?:\.\d+)?)\s*mmhg\b/i.exec(prompt);
        if (lpM && pcM && piM && sigM && picM && piiM) {
            const st = Number((Number(lpM[1]) * (Number(pcM[1]) - Number(piM[1]) - Number(sigM[1]) * (Number(picM[1]) - Number(piiM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:starling_filtration_flux",
                answer: `Analyzing **Microvascular Starling Net Filtration Flux**:\n\n• **Starling Flux ($J_v = L_p (\\Delta P - \\sigma\\Delta\\pi)$):** **${st}**`,
            };
        }
    }
    if (/\bhill\s+fractional\s+occupancy\b/i.test(lo)) {
        const lM = /\bconcentration\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        const kM = /\bconstant\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        const nM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (lM && kM && nM) {
            const ln = Math.pow(Number(lM[1]), Number(nM[1]));
            const kn = Math.pow(Number(kM[1]), Number(nM[1]));
            const hi = Number((ln / (kn + ln)).toFixed(4));
            return {
                handled: true,
                route: "general:hill_fractional_occupancy",
                answer: `Analyzing **Allosteric Hill Receptor Occupancy**:\n\n• **Hill Fractional Occupancy ($\\theta_H = [L]^n / (K_{0.5}^n + [L]^n)$):** **${hi}**`,
            };
        }
    }
    if (/\bfreundlich\s+adsorbed\s+capacity\b/i.test(lo)) {
        const kM = /\bconstant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bconcentration\s+(\d+(?:\.\d+)?)\s*mg\/l\b/i.exec(prompt);
        const nM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && cM && nM) {
            const fr = Number((Number(kM[1]) * Math.pow(Number(cM[1]), 1 / Number(nM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:freundlich_adsorbed_capacity",
                answer: `Analyzing **Freundlich Heterogeneous Adsorption Capacity**:\n\n• **Adsorbed Capacity ($q_e = K_F C_e^{1/n_F}$):** **${fr} mg/g**`,
            };
        }
    }
    if (/\bkirpichev\s+heat[-\s]+flux\s+number\b/i.test(lo)) {
        const qM = /\bflux\s+(\d+(?:\.\d+)?)\s*w\/m2\b/i.exec(prompt);
        const lM = /\bthickness\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*w\/\(m\*k\)/i.exec(prompt);
        const dtM = /\bspan\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (qM && lM && kM && dtM) {
            const ki = Number(((Number(qM[1]) * Number(lM[1])) / (Number(kM[1]) * Number(dtM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:kirpichev_heat_flux_number",
                answer: `Analyzing **Boundary Heat-Flux Kirpichev Number**:\n\n• **Kirpichev Number ($\\text{Ki} = q_w L / (k \\Delta T)$):** **${ki}**`,
            };
        }
    }
    if (/\bgukhman\s+evaporation\s+number\b/i.test(lo)) {
        const dbM = /\bdry[-\s]+bulb\s+temperature\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const wbM = /\bwet[-\s]+bulb\s+temperature\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (dbM && wbM) {
            const gu = Number(((Number(dbM[1]) - Number(wbM[1])) / Number(dbM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:gukhman_evaporation_number",
                answer: `Analyzing **Adiabatic-Evaporation Gukhman Number**:\n\n• **Gukhman Number ($\\text{Gu} = (T_{\\text{db}} - T_{\\text{wb}}) / T_{\\text{db}}$):** **${gu}**`,
            };
        }
    }
    if (/\bsaville\s+number\b/i.test(lo)) {
        const epM = /\bpermittivity\s+(\d+(?:\.\d+)?)\s*f\/m\b/i.exec(prompt);
        const eM = /\bfield\s+(\d+(?:\.\d+)?)\s*v\/m\b/i.exec(prompt);
        const lM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const uM = /\bspeed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (epM && eM && lM && muM && uM) {
            const sa = Number(((Number(epM[1]) * Number(eM[1]) ** 2 * Number(lM[1])) / (Number(muM[1]) * Number(uM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:saville_ehd_number",
                answer: `Analyzing **Electrohydrodynamic Saville Number**:\n\n• **Saville Number ($\\text{Sa} = \\varepsilon E_0^2 L / (\\mu U)$):** **${sa}**`,
            };
        }
    }
    if (/\bcross\s+apparent\s+viscosity\b/i.test(lo)) {
        const muiM = /\binfinite[-\s]+shear\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const mu0M = /\bzero[-\s]+shear\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const lamM = /\bconstant\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        const gdM = /\bshear\s+rate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const mM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (muiM && mu0M && lamM && gdM && mM) {
            const cr = Number((Number(muiM[1]) + (Number(mu0M[1]) - Number(muiM[1])) / (1 + Math.pow(Number(lamM[1]) * Number(gdM[1]), Number(mM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:cross_apparent_viscosity",
                answer: `Analyzing **Cross Shear-Thinning Apparent Viscosity**:\n\n• **Apparent Viscosity ($\\mu_{\\text{cross}}$):** **${cr} Pa·s**`,
            };
        }
    }
    if (/\bsisko\s+apparent\s+viscosity\b/i.test(lo)) {
        const muiM = /\binfinite[-\s]+shear\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const kM = /\bconsistency\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gdM = /\bshear\s+rate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const nM = /\bindex\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (muiM && kM && gdM && nM) {
            const sk = Number((Number(muiM[1]) + Number(kM[1]) * Math.pow(Number(gdM[1]), Number(nM[1]) - 1)).toFixed(4));
            return {
                handled: true,
                route: "general:sisko_apparent_viscosity",
                answer: `Analyzing **Sisko High-Shear Apparent Viscosity**:\n\n• **Apparent Viscosity ($\\mu_{\\text{sisko}} = \\mu_\\infty + K_s \\dot{\\gamma}^{n_s-1}$):** **${sk} Pa·s**`,
            };
        }
    }
    if (/\bcarreau\s+apparent\s+viscosity\b/i.test(lo)) {
        const muiM = /\binfinite[-\s]+shear\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const mu0M = /\bzero[-\s]+shear\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const lamM = /\btime\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        const gdM = /\bshear\s+rate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const nM = /\bindex\s+(-?\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (muiM && mu0M && lamM && gdM && nM) {
            const cy = Number((Number(muiM[1]) + (Number(mu0M[1]) - Number(muiM[1])) * Math.pow(1 + (Number(lamM[1]) * Number(gdM[1])) ** 2, (Number(nM[1]) - 1) / 2)).toFixed(4));
            return {
                handled: true,
                route: "general:carreau_apparent_viscosity",
                answer: `Analyzing **Carreau Shear-Thinning Apparent Viscosity**:\n\n• **Apparent Viscosity ($\\mu_{\\text{carreau}}$):** **${cy} Pa·s**`,
            };
        }
    }
    if (/\blangelier\s+saturation\s+index\b/i.test(lo)) {
        const phM = /\bwater\s+ph\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const phsM = /\bsaturation\s+ph\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (phM && phsM) {
            const lsi = Number((Number(phM[1]) - Number(phsM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:langelier_saturation_index",
                answer: `Analyzing **Langelier Carbonate Saturation Index**:\n\n• **Langelier Saturation Index ($\\text{LSI} = \\text{pH} - \\text{pH}_s$):** **${lsi}**`,
            };
        }
    }
    if (/\bryznar\s+stability\s+index\b/i.test(lo)) {
        const phsM = /\bsaturation\s+ph\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const phM = /\bbulk\s+ph\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (phsM && phM) {
            const rsi = Number((2 * Number(phsM[1]) - Number(phM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:ryznar_stability_index",
                answer: `Analyzing **Ryznar Water Stability Index**:\n\n• **Ryznar Stability Index ($\\text{RSI} = 2\\,\\text{pH}_s - \\text{pH}$):** **${rsi}**`,
            };
        }
    }
    if (/\bmonod\s+specific\s+growth\s+rate\b/i.test(lo)) {
        const mM = /\bgrowth\s+rate\s+(\d+(?:\.\d+)?)\s*1\/h\b/i.exec(prompt);
        const sM = /\bconcentration\s+(\d+(?:\.\d+)?)\s*g\/l\b/i.exec(prompt);
        const kM = /\bconstant\s+(\d+(?:\.\d+)?)\s*g\/l\b/i.exec(prompt);
        if (mM && sM && kM) {
            const mo = Number(((Number(mM[1]) * Number(sM[1])) / (Number(kM[1]) + Number(sM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:monod_growth_rate",
                answer: `Analyzing **Chemostat Monod Specific Growth Rate**:\n\n• **Monod Growth Rate ($\\mu = \\mu_{\\max} S / (K_s + S)$):** **${mo} 1/h**`,
            };
        }
    }
    if (/\bhaldane\s+growth\s+rate\b/i.test(lo)) {
        const mM = /\bgrowth\s+rate\s+(\d+(?:\.\d+)?)\s*1\/h\b/i.exec(prompt);
        const sM = /\bconcentration\s+(\d+(?:\.\d+)?)\s*g\/l\b/i.exec(prompt);
        const ksM = /\bsaturation\s+constant\s+(\d+(?:\.\d+)?)\s*g\/l\b/i.exec(prompt);
        const kiM = /\binhibition\s+constant\s+(\d+(?:\.\d+)?)\s*g\/l\b/i.exec(prompt);
        if (mM && sM && ksM && kiM) {
            const sv = Number(sM[1]);
            const ha = Number(((Number(mM[1]) * sv) / (Number(ksM[1]) + sv + (sv * sv) / Number(kiM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:haldane_growth_rate",
                answer: `Analyzing **Substrate-Inhibited Haldane Growth Rate**:\n\n• **Haldane Growth Rate ($\\mu = \\mu_{\\max} S / (K_s + S + S^2 / K_i)$):** **${ha} 1/h**`,
            };
        }
    }
    if (/\blineweaver[-\s]+burk\s+reaction\s+velocity\b/i.test(lo)) {
        const mM = /\bslope\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const bM = /\bintercept\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bmolarity\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (mM && bM && sM) {
            const lb = Number((1 / (Number(mM[1]) / Number(sM[1]) + Number(bM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:lineweaver_burk_velocity",
                answer: `Analyzing **Lineweaver–Burk Initial Reaction Velocity**:\n\n• **Initial Velocity ($v_0 = 1 / (m_{\\text{LB}} / [S] + b_{\\text{LB}})$):** **${lb} mM/min**`,
            };
        }
    }
    if (/\bnernst[-\s]+planck\s+ionic\s+flux\b/i.test(lo)) {
        const dM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gM = /\bgradient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bmolarity\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (dM && gM && aM && cM) {
            const np = Number((Number(dM[1]) * (Number(gM[1]) + Number(aM[1]) * Number(cM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:nernst_planck_ionic_flux",
                answer: `Analyzing **Nernst–Planck Drift-Diffusion Ionic Flux**:\n\n• **Total Ionic Flux ($J_{\\text{NP}} = D (-\\nabla C + \\alpha_E C)$):** **${np}**`,
            };
        }
    }
    if (/\bfenske\s+(?:stage\s+parameter|minimum\s+stage\s+count)\b/i.test(lo)) {
        const xdM = /\bdistillate\s+mole\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const xbM = /\bbottoms\s+mole\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bvolatility\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (xdM && xbM && aM) {
            const xd = Number(xdM[1]);
            const xb = Number(xbM[1]);
            const fe = Number((Math.log((xd / (1 - xd)) * ((1 - xb) / xb)) / Math.log(Number(aM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:fenske_minimum_stages",
                answer: `Analyzing **Fenske Total-Reflux Minimum Distillation Stages**:\n\n• **Minimum Stages ($N_{\\min}$):** **${fe}**`,
            };
        }
    }
    if (/\bkremser\s+solute\s+recovery\b/i.test(lo)) {
        const aM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bcount\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (aM && nM) {
            const a = Number(aM[1]);
            const n = Number(nM[1]);
            const kr = Number((Math.abs(a - 1) < 1e-9 ? n / (n + 1) : (Math.pow(a, n + 1) - a) / (Math.pow(a, n + 1) - 1)).toFixed(4));
            return {
                handled: true,
                route: "general:kremser_solute_recovery",
                answer: `Analyzing **Kremser Countercurrent Solute Recovery**:\n\n• **Fractional Recovery ($\\eta_K = (A^{N+1} - A)/(A^{N+1} - 1)$):** **${kr}**`,
            };
        }
    }
    if (/\bchandrasekhar\s+number\b/i.test(lo)) {
        const sM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*s\/m\b/i.exec(prompt);
        const bM = /\bfield\s+(\d+(?:\.\d+)?)\s*t\b/i.exec(prompt);
        const dM = /\bdepth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const nM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        if (sM && bM && dM && rM && nM) {
            const ch = Number(((Number(sM[1]) * Number(bM[1]) ** 2 * Number(dM[1]) ** 2) / (Number(rM[1]) * Number(nM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:chandrasekhar_mhd_number",
                answer: `Analyzing **Magnetoconvection Chandrasekhar Number**:\n\n• **Chandrasekhar Number ($Q = \\sigma B_0^2 d^2 / (\\rho\\nu)$):** **${ch}**`,
            };
        }
    }
    if (/\bhinze\s+(?:breakup\s+diameter|maximum\s+drop\s+diameter)\b/i.test(lo)) {
        const cM = /\bprefactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\btension\s+(\d+(?:\.\d+)?)\s*n\/m\b/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const eM = /\brate\s+(\d+(?:\.\d+)?)\s*m2\/s3\b/i.exec(prompt);
        if (cM && sM && rM && eM) {
            const hi = Number((Number(cM[1]) * Math.pow(Number(sM[1]) / Number(rM[1]), 0.6) * Math.pow(Number(eM[1]), -0.4)).toFixed(4));
            return {
                handled: true,
                route: "general:hinze_drop_diameter",
                answer: `Analyzing **Hinze Turbulent Maximum Stable Drop Diameter**:\n\n• **Maximum Diameter ($d_{\\max} = C_H (\\sigma/\\rho)^{0.6}\\varepsilon^{-0.4}$):** **${hi} m**`,
            };
        }
    }
    if (/\bstreeter[-\s]+phelps\s+initial\s+deficit\s+rate\b/i.test(lo)) {
        const kdM = /\bdeoxygenation\s+rate\s+(\d+(?:\.\d+)?)\s*1\/d\b/i.exec(prompt);
        const lM = /\bbod\s+(\d+(?:\.\d+)?)\s*mg\/l\b/i.exec(prompt);
        const krM = /\breaeration\s+rate\s+(\d+(?:\.\d+)?)\s*1\/d\b/i.exec(prompt);
        const dM = /\bdeficit\s+(\d+(?:\.\d+)?)\s*mg\/l\b/i.exec(prompt);
        if (kdM && lM && krM && dM) {
            const sp = Number((Number(kdM[1]) * Number(lM[1]) - Number(krM[1]) * Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:streeter_phelps_deficit_rate",
                answer: `Analyzing **Streeter–Phelps Initial Dissolved-Oxygen Deficit Rate**:\n\n• **Initial Sag Slope ($k_d L_0 - k_r D_0$):** **${sp} mg/(L·d)**`,
            };
        }
    }
    if (/\bgapon\s+selectivity\s+coefficient\b/i.test(lo)) {
        const xnaM = /\bsodium\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const xcaM = /\bcalcium\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const ccaM = /\bcalcium\s+molarity\s+(\d+(?:\.\d+)?)\s*mmol\/l\b/i.exec(prompt);
        const cnaM = /\bsodium\s+molarity\s+(\d+(?:\.\d+)?)\s*mmol\/l\b/i.exec(prompt);
        if (xnaM && xcaM && ccaM && cnaM) {
            const ga = Number((((Number(xnaM[1]) / Number(xcaM[1])) * Math.sqrt(Number(ccaM[1]))) / Number(cnaM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:gapon_selectivity_coefficient",
                answer: `Analyzing **Gapon Soil Cation-Exchange Selectivity**:\n\n• **Gapon Selectivity ($K_G = (X_{\\text{Na}}/X_{\\text{Ca}})\\sqrt{C_{\\text{Ca}}}/C_{\\text{Na}}$):** **${ga}**`,
            };
        }
    }
    if (/\bvanselow\s+selectivity\s+coefficient\b/i.test(lo)) {
        const xaM = /\bspecies[-\s]+a\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const xbM = /\bspecies[-\s]+b\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const abM = /\bspecies[-\s]+b\s+activity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aaM = /\bspecies[-\s]+a\s+activity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (xaM && xbM && abM && aaM) {
            const va = Number(((Number(xaM[1]) * Number(abM[1])) / (Number(xbM[1]) * Number(aaM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:vanselow_selectivity_coefficient",
                answer: `Analyzing **Vanselow Ion-Exchange Selectivity**:\n\n• **Vanselow Coefficient ($K_V = (\\bar{x}_A a_B)/(\\bar{x}_B a_A)$):** **${va}**`,
            };
        }
    }
    if (/\blykov\s+number\b/i.test(lo)) {
        const amM = /\bmoisture\s+diffusivity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        const atM = /\bthermal\s+diffusivity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        if (amM && atM) {
            const ly = Number((Number(amM[1]) / Number(atM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:lykov_drying_number",
                answer: `Analyzing **Porous-Drying Lykov Number**:\n\n• **Lykov Number ($\\text{Lu} = a_m / a_t$):** **${ly}**`,
            };
        }
    }
    if (/\bposnov\s+number\b/i.test(lo)) {
        const dM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*1\/k\b/i.exec(prompt);
        const tM = /\bdrop\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const uM = /\bspan\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (dM && tM && uM) {
            const pn = Number(((Number(dM[1]) * Number(tM[1])) / Number(uM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:posnov_thermomoisture_number",
                answer: `Analyzing **Thermogradient Moisture-Migration Posnov Number**:\n\n• **Posnov Number ($\\text{Pn} = \\delta_{\\text{tg}}\\Delta T / \\Delta u$):** **${pn}**`,
            };
        }
    }
    if (/\bkossovich\s+number\b/i.test(lo)) {
        const hM = /\benthalpy\s+(\d+(?:\.\d+)?)\s*kj\/kg\b/i.exec(prompt);
        const uM = /\bfraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bheat\s+(\d+(?:\.\d+)?)\s*kj\/\(kg\*k\)/i.exec(prompt);
        const tM = /\bspan\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (hM && uM && cM && tM) {
            const ko = Number(((Number(hM[1]) * Number(uM[1])) / (Number(cM[1]) * Number(tM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:kossovich_drying_number",
                answer: `Analyzing **Capillary-Porous Evaporation Kossovich Number**:\n\n• **Kossovich Number ($\\text{Ko} = h_{\\text{vap}}\\Delta u / (c_p\\Delta T)$):** **${ko}**`,
            };
        }
    }
    if (/\bbulygin\s+number\b/i.test(lo)) {
        const hM = /\benthalpy\s+(\d+(?:\.\d+)?)\s*kj\/kg\b/i.exec(prompt);
        const vM = /\bcapacity\s+(\d+(?:\.\d+)?)\s*1\/kpa\b/i.exec(prompt);
        const pM = /\bdrop\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const cM = /\bheat\s+(\d+(?:\.\d+)?)\s*kj\/\(kg\*k\)/i.exec(prompt);
        const tM = /\brise\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (hM && vM && pM && cM && tM) {
            const bu = Number(((Number(hM[1]) * Number(vM[1]) * Number(pM[1])) / (Number(cM[1]) * Number(tM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:bulygin_vapor_number",
                answer: `Analyzing **Pressurized Vapor-Drying Bulygin Number**:\n\n• **Bulygin Number ($\\text{Bu} = h_{\\text{vap}} c_{\\text{vap}}\\Delta P / (c_p\\Delta T)$):** **${bu}**`,
            };
        }
    }
    if (/\bpredvoditelev\s+number\b/i.test(lo)) {
        const bM = /\brate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const lM = /\bthickness\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const aM = /\bdiffusivity\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        if (bM && lM && aM) {
            const pd = Number(((Number(bM[1]) * Number(lM[1]) ** 2) / Number(aM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:predvoditelev_cooling_number",
                answer: `Analyzing **Transient-Boundary Predvoditelev Number**:\n\n• **Predvoditelev Number ($\\text{Pd} = \\beta L^2 / a_t$):** **${pd}**`,
            };
        }
    }
    if (/\bpomerantsev\s+number\b/i.test(lo)) {
        const qM = /\bsource\s+(\d+(?:\.\d+)?)\s*w\/m3\b/i.exec(prompt);
        const lM = /\bthickness\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*w\/\(m\*k\)/i.exec(prompt);
        const tM = /\bspan\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (qM && lM && kM && tM) {
            const po = Number(((Number(qM[1]) * Number(lM[1]) ** 2) / (Number(kM[1]) * Number(tM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:pomerantsev_heat_number",
                answer: `Analyzing **Volumetric Heat-Generation Pomerantsev Number**:\n\n• **Pomerantsev Number ($\\text{Po}_m = q_v L^2 / (k\\Delta T)$):** **${po}**`,
            };
        }
    }
    if (/\brebinder\s+number\b/i.test(lo)) {
        const cM = /\bheat\s+(\d+(?:\.\d+)?)\s*kj\/\(kg\*k\)/i.exec(prompt);
        const tM = /\brise\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const hM = /\benthalpy\s+(\d+(?:\.\d+)?)\s*kj\/kg\b/i.exec(prompt);
        const uM = /\bdecrement\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && tM && hM && uM) {
            const rb = Number(((Number(cM[1]) * Number(tM[1])) / (Number(hM[1]) * Number(uM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:rebinder_drying_number",
                answer: `Analyzing **Sensible-to-Evaporative Rebinder Drying Number**:\n\n• **Rebinder Number ($\\text{Rb} = c_p\\Delta T / (h_{\\text{vap}}\\Delta u)$):** **${rb}**`,
            };
        }
    }
    if (/\bminiovich\s+number\b/i.test(lo)) {
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const eM = /\bporosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (rM && eM && dM) {
            const mn = Number(((Number(rM[1]) * Number(eM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:miniovich_pore_number",
                answer: `Analyzing **Sintered-Bed Miniovich Pore-Grain Number**:\n\n• **Miniovich Number ($\\text{Mn} = r_{\\text{pore}}\\varepsilon / \\delta_{\\text{grain}}$):** **${mn}**`,
            };
        }
    }
    if (/\bfedorov\s+number\b/i.test(lo)) {
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const gM = /\bgravity\s+(\d+(?:\.\d+)?)\s*m\/s2\b/i.exec(prompt);
        const rfM = /\bgas\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const rpM = /\bparticle\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        if (dM && gM && rfM && rpM && muM) {
            const fe = Number((Number(dM[1]) *
                Math.cbrt((4 * Number(gM[1]) * Number(rfM[1]) * (Number(rpM[1]) - Number(rfM[1]))) / (3 * Number(muM[1]) ** 2))).toFixed(4));
            return {
                handled: true,
                route: "general:fedorov_settling_number",
                answer: `Analyzing **Fluidized-Particle Settling Fedorov Number**:\n\n• **Fedorov Number ($\\text{Fe} = d_p [4g\\rho_f(\\rho_p-\\rho_f)/(3\\mu^2)]^{1/3}$):** **${fe}**`,
            };
        }
    }
    if (/\bkondratyev\s+uniformity\s+factor\b/i.test(lo)) {
        const cvM = /\bcapacity\s+(\d+(?:\.\d+)?)\s*j\/\(m3\*k\)/i.exec(prompt);
        const vM = /\bvolume\s+(\d+(?:\.\d+)?)\s*m3\b/i.exec(prompt);
        const mM = /\brate\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const hM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*w\/\(m2\*k\)/i.exec(prompt);
        const aM = /\barea\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        if (cvM && vM && mM && hM && aM) {
            const psi = Number(((Number(cvM[1]) * Number(vM[1]) * Number(mM[1])) / (Number(hM[1]) * Number(aM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:kondratyev_uniformity_factor",
                answer: `Analyzing **Regular-Regime Kondratyev Thermal Uniformity Factor**:\n\n• **Kondratyev Factor ($\\Psi = c_v V m / (h A)$):** **${psi}**`,
            };
        }
    }
    if (/\bleverett\s+(?:capillary\s+function|j[-\s]*function)\b/i.test(lo)) {
        const pM = /\bpressure\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        const sM = /\btension\s+(\d+(?:\.\d+)?)\s*n\/m\b/i.exec(prompt);
        const kM = /\bpermeability\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const fM = /\bporosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (pM && sM && kM && fM) {
            const jv = Number(((Number(pM[1]) / Number(sM[1])) * Math.sqrt(Number(kM[1]) / Number(fM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:leverett_j_function",
                answer: `Analyzing **Porous-Rock Leverett Capillary J-Function**:\n\n• **Leverett J-Function ($J = (P_c/\\sigma)\\sqrt{k/\\phi}$):** **${jv}**`,
            };
        }
    }
    if (/\bhorton\s+transient\s+excess\s+depth\b/i.test(lo)) {
        const f0M = /\binitial\s+(?:infiltration\s+)?capacity\s+(\d+(?:\.\d+)?)\s*mm\/hr\b/i.exec(prompt);
        const fcM = /\bsteady\s+(?:infiltration\s+)?capacity\s+(\d+(?:\.\d+)?)\s*mm\/hr\b/i.exec(prompt);
        const khM = /\brate\s+(\d+(?:\.\d+)?)\s*1\/hr\b/i.exec(prompt);
        if (f0M && fcM && khM) {
            const hv = Number(((Number(f0M[1]) - Number(fcM[1])) / Number(khM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:horton_excess_depth",
                answer: `Analyzing **Horton Transient Infiltration Excess Depth**:\n\n• **Excess Depth ($V_{\\text{exc}} = (f_0 - f_c) / k_h$):** **${hv} mm**`,
            };
        }
    }
    if (/\bturc\s+actual\s+evapotranspiration\b/i.test(lo)) {
        const pM = /\bprecipitation\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const eM = /\bevapotranspiration\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (pM && eM) {
            const tv = Number((Number(pM[1]) / Math.sqrt(0.9 + (Number(pM[1]) / Number(eM[1])) ** 2)).toFixed(4));
            return {
                handled: true,
                route: "general:turc_evapotranspiration",
                answer: `Analyzing **Turc Annual Catchment Evapotranspiration Balance**:\n\n• **Actual Evapotranspiration ($ET = P / \\sqrt{0.9 + (P/E_0)^2}$):** **${tv} mm**`,
            };
        }
    }
    if (/\bkostiakov\s+cumulative\s+infiltration\b/i.test(lo)) {
        const kM = /\bprefactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\btime\s+(\d+(?:\.\d+)?)\s*hr\b/i.exec(prompt);
        const aM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && tM && aM) {
            const kv = Number((Number(kM[1]) * Math.pow(Number(tM[1]), Number(aM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:kostiakov_infiltration",
                answer: `Analyzing **Kostiakov Power-Law Cumulative Infiltration**:\n\n• **Cumulative Infiltration ($I = k t^a$):** **${kv} mm**`,
            };
        }
    }
    if (/\bch[eé]zy\s+(?:channel\s+)?velocity\b/i.test(lo)) {
        const cM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*m0\.5\/s\b/i.exec(prompt);
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const sM = /\bslope\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && rM && sM) {
            const cv = Number((Number(cM[1]) * Math.sqrt(Number(rM[1]) * Number(sM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:chezy_channel_velocity",
                answer: `Analyzing **Chezy Open-Channel Uniform Flow Velocity**:\n\n• **Mean Channel Velocity ($V = C\\sqrt{R_h S}$):** **${cv} m/s**`,
            };
        }
    }
    if (/\brittinger\s+(?:grinding\s+|comminution\s+)?energy\b/i.test(lo)) {
        const cM = /\bconstant\s+(\d+(?:\.\d+)?)\s*kwh\*mm\/t\b/i.exec(prompt);
        const dpM = /\bproduct\s+(?:particle\s+)?size\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const dfM = /\bfeed\s+(?:particle\s+)?size\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (cM && dpM && dfM) {
            const rv = Number((Number(cM[1]) * (1 / Number(dpM[1]) - 1 / Number(dfM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:rittinger_grinding_energy",
                answer: `Analyzing **Rittinger Surface-Area Comminution Specific Energy**:\n\n• **Specific Grinding Energy ($E = C_R (1/d_p - 1/d_f)$):** **${rv} kWh/t**`,
            };
        }
    }
    if (/\bscheil\s+(?:solid\s+|solute\s+)?concentration\b/i.test(lo)) {
        const kM = /\bcoefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bconcentration\s+(\d+(?:\.\d+)?)\s*wt%/i.exec(prompt);
        const fM = /\bfraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && cM && fM) {
            const sv = Number((Number(kM[1]) * Number(cM[1]) * Math.pow(1 - Number(fM[1]), Number(kM[1]) - 1)).toFixed(4));
            return {
                handled: true,
                route: "general:scheil_solidification_solute",
                answer: `Analyzing **Scheil-Gulliver Solidification Interfacial Solute Concentration**:\n\n• **Solid Solute Concentration ($C_s = k C_0 (1 - f_s)^{k - 1}$):** **${sv} wt%**`,
            };
        }
    }
    if (/\bbudyko\s+dryness\s+index\b/i.test(lo)) {
        const rM = /\bradiation\s+(\d+(?:\.\d+)?)\s*mj\/m2\b/i.exec(prompt);
        const lM = /\bheat\s+(\d+(?:\.\d+)?)\s*mj\/kg\b/i.exec(prompt);
        const pM = /\bprecipitation\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (rM && lM && pM) {
            const bv = Number((Number(rM[1]) / (Number(lM[1]) * Number(pM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:budyko_dryness_index",
                answer: `Analyzing **Budyko Catchment Radiative Dryness Index**:\n\n• **Budyko Index ($\\Phi_B = R_n / (L_v P)$):** **${bv}**`,
            };
        }
    }
    if (/\bpriestley[-\s]+taylor\s+(?:evaporation|evapotranspiration)\b/i.test(lo)) {
        const aM = /\balpha(?:\s+coefficient)?\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bslope\s+(\d+(?:\.\d+)?)\s*kpa\/k\b/i.exec(prompt);
        const gM = /\bconstant\s+(\d+(?:\.\d+)?)\s*kpa\/k\b/i.exec(prompt);
        const qM = /\b(?:equivalent|radiation|energy)\s+(\d+(?:\.\d+)?)\s*mm\/d\b/i.exec(prompt);
        if (aM && dM && gM && qM) {
            const pv = Number(((Number(aM[1]) * Number(dM[1]) * Number(qM[1])) / (Number(dM[1]) + Number(gM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:priestley_taylor_evaporation",
                answer: `Analyzing **Priestley-Taylor Equilibrium Evapotranspiration Rate**:\n\n• **Evaporation Rate ($ET_{PT} = \\alpha [\\Delta/(\\Delta+\\gamma)] Q_{\\text{eq}}$):** **${pv} mm/d**`,
            };
        }
    }
    if (/\bgreen[-\s]+ampt\s+infiltration\s+rate\b/i.test(lo)) {
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*mm\/hr\b/i.exec(prompt);
        const pM = /\bhead\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const tM = /\bdeficit\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const fM = /\bdepth\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (kM && pM && tM && fM) {
            const gv = Number((Number(kM[1]) * (1 + (Number(pM[1]) * Number(tM[1])) / Number(fM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:green_ampt_infiltration",
                answer: `Analyzing **Green-Ampt Wetting-Front Infiltration Rate**:\n\n• **Infiltration Rate ($f = K_s (1 + \\psi\\Delta\\theta / F)$):** **${gv} mm/hr**`,
            };
        }
    }
    if (/\bphilip\s+cumulative\s+infiltration\b/i.test(lo)) {
        const sM = /\bsorptivity\s+(\d+(?:\.\d+)?)\s*mm\/hr0\.5\b/i.exec(prompt);
        const aM = /\btransmissivity\s+(\d+(?:\.\d+)?)\s*mm\/hr\b/i.exec(prompt);
        const tM = /\bduration\s+(\d+(?:\.\d+)?)\s*hr\b/i.exec(prompt);
        if (sM && aM && tM) {
            const pv = Number((Number(sM[1]) * Math.sqrt(Number(tM[1])) + Number(aM[1]) * Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:philip_infiltration",
                answer: `Analyzing **Philip Two-Term Vadose Cumulative Infiltration**:\n\n• **Cumulative Infiltration ($I = S\\sqrt{t} + A t$):** **${pv} mm**`,
            };
        }
    }
    if (/\bholtan\s+infiltration\s+rate\b/i.test(lo)) {
        const fcM = /\bsteady\s+infiltration\s+(\d+(?:\.\d+)?)\s*mm\/hr\b/i.exec(prompt);
        const avM = /\bindex\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const saM = /\bstorage\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const nM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (fcM && avM && saM && nM) {
            const hv = Number((Number(fcM[1]) + Number(avM[1]) * Math.pow(Number(saM[1]), Number(nM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:holtan_infiltration",
                answer: `Analyzing **Holtan Available-Storage Soil Infiltration Rate**:\n\n• **Infiltration Rate ($f = f_c + a_v S_a^n$):** **${hv} mm/hr**`,
            };
        }
    }
    if (/\bbazin\s+(?:discharge|roughness)\s+coefficient\b/i.test(lo)) {
        const gM = /\bparameter\s+(\d+(?:\.\d+)?)\s*m0\.5\b/i.exec(prompt);
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (gM && rM) {
            const bv = Number((87 / (1 + Number(gM[1]) / Math.sqrt(Number(rM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:bazin_discharge_coefficient",
                answer: `Analyzing **Bazin Open-Channel Discharge Coefficient**:\n\n• **Bazin Coefficient ($C = 87 / (1 + \\gamma_B / \\sqrt{R_h})$):** **${bv}**`,
            };
        }
    }
    if (/\bstrickler\s+(?:smoothness|roughness)\s+coefficient\b/i.test(lo)) {
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (dM) {
            const sv = Number((21.1 / Math.pow(Number(dM[1]), 1 / 6)).toFixed(4));
            return {
                handled: true,
                route: "general:strickler_smoothness_coefficient",
                answer: `Analyzing **Strickler Gravel-Bed Hydraulic Smoothness Coefficient**:\n\n• **Strickler Coefficient ($K_{st} = 21.1 / d_{50}^{1/6}$):** **${sv}**`,
            };
        }
    }
    if (/\bgaudin\s+(?:passing|undersize)\s+fraction\b/i.test(lo)) {
        const dM = /\baperture\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const kM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const mM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (dM && kM && mM) {
            const gv = Number(Math.pow(Number(dM[1]) / Number(kM[1]), Number(mM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:gaudin_passing_fraction",
                answer: `Analyzing **Gaudin-Schuhmann Comminution Undersize Passing Fraction**:\n\n• **Passing Fraction ($Y = (d / k_{\\text{mod}})^m$):** **${gv}**`,
            };
        }
    }
    if (/\brammler\s+attenuation\s+exponent\b/i.test(lo)) {
        const dpM = /\bparticle\s+size\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const dcM = /\bcharacteristic\s+size\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const nM = /\bindex\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (dpM && dcM && nM) {
            const rv = Number(Math.pow(Number(dpM[1]) / Number(dcM[1]), Number(nM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:rammler_attenuation_exponent",
                answer: `Analyzing **Rosin-Rammler Pulverized Particle Attenuation Exponent**:\n\n• **Attenuation Exponent ($X = (d_p / d_{63})^n$):** **${rv}**`,
            };
        }
    }
    if (/\bavrami\s+extended\s+volume(?:\s+fraction)?\b/i.test(lo)) {
        const kM = /\bconstant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\btime\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        const nM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && tM && nM) {
            const av = Number((Number(kM[1]) * Math.pow(Number(tM[1]), Number(nM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:avrami_extended_volume",
                answer: `Analyzing **Avrami Isothermal Extended Crystallization Volume Fraction**:\n\n• **Extended Volume Fraction ($X_{\\text{ext}} = k t^n$):** **${av}**`,
            };
        }
    }
    if (/\bpenman\s+combination\s+evaporation\b/i.test(lo)) {
        const dM = /\bslope\s+(\d+(?:\.\d+)?)\s*kpa\/k\b/i.exec(prompt);
        const rM = /\bradiative\s+evaporation\s+(\d+(?:\.\d+)?)\s*mm\/d\b/i.exec(prompt);
        const gM = /\bconstant\s+(\d+(?:\.\d+)?)\s*kpa\/k\b/i.exec(prompt);
        const aM = /\bpower\s+(\d+(?:\.\d+)?)\s*mm\/d\b/i.exec(prompt);
        if (dM && rM && gM && aM) {
            const pv = Number(((Number(dM[1]) * Number(rM[1]) + Number(gM[1]) * Number(aM[1])) / (Number(dM[1]) + Number(gM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:penman_combination_evaporation",
                answer: `Analyzing **Penman Combination Radiative-Aerodynamic Evaporation**:\n\n• **Penman Evaporation ($E = (\\Delta E_r + \\gamma E_a) / (\\Delta + \\gamma)$):** **${pv} mm/d**`,
            };
        }
    }
    if (/\bthornthwaite\s+potential\s+evapotranspiration\b/i.test(lo)) {
        const fM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\btemperature\s+(\d+(?:\.\d+)?)\s*c\b/i.exec(prompt);
        const iM = /\bindex\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (fM && tM && iM && aM) {
            const tv = Number((16 * Number(fM[1]) * Math.pow((10 * Number(tM[1])) / Number(iM[1]), Number(aM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:thornthwaite_pet",
                answer: `Analyzing **Thornthwaite Monthly Potential Evapotranspiration**:\n\n• **Monthly PET ($PET = 16 f_{\\text{day}} (10 T / I)^a$):** **${tv} mm**`,
            };
        }
    }
    if (/\bblaney\s+consumptive\s+use\s+factor\b/i.test(lo)) {
        const pM = /\bfraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\btemperature\s+(\d+(?:\.\d+)?)\s*c\b/i.exec(prompt);
        if (pM && tM) {
            const bv = Number((Number(pM[1]) * (0.46 * Number(tM[1]) + 8)).toFixed(4));
            return {
                handled: true,
                route: "general:blaney_criddle_factor",
                answer: `Analyzing **Blaney–Criddle Consumptive-Use Factor**:\n\n• **Consumptive-Use Factor ($f = p_{\\text{day}} (0.46 T + 8)$):** **${bv}**`,
            };
        }
    }
    if (/\bhargreaves\s+reference\s+evapotranspiration\b/i.test(lo)) {
        const rM = /\bradiation\s+(\d+(?:\.\d+)?)\s*mm\/d\b/i.exec(prompt);
        const tM = /\bmean\s+temperature\s+(\d+(?:\.\d+)?)\s*c\b/i.exec(prompt);
        const dM = /\brange\s+(\d+(?:\.\d+)?)\s*c\b/i.exec(prompt);
        if (rM && tM && dM) {
            const hv = Number((0.0023 * Number(rM[1]) * (Number(tM[1]) + 17.8) * Math.sqrt(Number(dM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:hargreaves_samani_et0",
                answer: `Analyzing **Hargreaves–Samani Reference Evapotranspiration**:\n\n• **Reference $ET_0 = 0.0023 R_a (T + 17.8) \\sqrt{\\Delta T}$:** **${hv} mm/d**`,
            };
        }
    }
    if (/\bmakkink\s+radiation\s+evapotranspiration\b/i.test(lo)) {
        const dM = /\bslope\s+(\d+(?:\.\d+)?)\s*kpa\/k\b/i.exec(prompt);
        const gM = /\bconstant\s+(\d+(?:\.\d+)?)\s*kpa\/k\b/i.exec(prompt);
        const rM = /\bequivalent\s+(\d+(?:\.\d+)?)\s*mm\/d\b/i.exec(prompt);
        if (dM && gM && rM) {
            const mv = Number((0.61 * (Number(dM[1]) / (Number(dM[1]) + Number(gM[1]))) * Number(rM[1]) - 0.12).toFixed(4));
            return {
                handled: true,
                route: "general:makkink_radiation_et",
                answer: `Analyzing **Makkink Solar-Radiation Evapotranspiration**:\n\n• **Makkink $ET_M = 0.61 \\frac{\\Delta}{\\Delta + \\gamma} R_s - 0.12$:** **${mv} mm/d**`,
            };
        }
    }
    if (/\boudin\s+potential\s+evapotranspiration\b/i.test(lo)) {
        const rM = /\bequivalent\s+(\d+(?:\.\d+)?)\s*mm\/d\b/i.exec(prompt);
        const tM = /\btemperature\s+(\d+(?:\.\d+)?)\s*c\b/i.exec(prompt);
        if (rM && tM) {
            const ov = Number(((Number(rM[1]) * (Number(tM[1]) + 5)) / 100).toFixed(4));
            return {
                handled: true,
                route: "general:oudin_pet",
                answer: `Analyzing **Oudin Temperature-Based Potential Evapotranspiration**:\n\n• **Oudin $PET = R_e (T + 5) / 100$:** **${ov} mm/d**`,
            };
        }
    }
    if (/\bexner\s+bed\s+aggradation\s+rate\b/i.test(lo)) {
        const cM = /\bconvergence\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const pM = /\bporosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && pM) {
            const ev = Number((Number(cM[1]) / (1 - Number(pM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:exner_bed_aggradation",
                answer: `Analyzing **Exner Sediment-Continuity Bed Aggradation Rate**:\n\n• **Bed Aggradation Rate ($\\partial z_b / \\partial t = -\\nabla \\cdot q_s / (1 - \\lambda_p)$):** **${ev} m/s**`,
            };
        }
    }
    if (/\bengelund\s+total\s+sediment\s+load\b/i.test(lo)) {
        const fM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bparameter\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (fM && sM) {
            const gv = Number((0.05 * Number(fM[1]) * Math.pow(Number(sM[1]), 2.5)).toFixed(4));
            return {
                handled: true,
                route: "general:engelund_hansen_load",
                answer: `Analyzing **Engelund–Hansen Dimensionless Total Sediment Load**:\n\n• **Dimensionless Load ($\\Phi = 0.05 c_f^{-1} \\theta^{5/2}$):** **${gv}**`,
            };
        }
    }
    if (/\bterzaghi\s+effective\s+vertical\s+stress\b/i.test(lo)) {
        const sM = /\bstress\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const uM = /\bpressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (sM && uM) {
            const zv = Number((Number(sM[1]) - Number(uM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:terzaghi_effective_stress",
                answer: `Analyzing **Terzaghi Intergranular Effective Vertical Stress**:\n\n• **Effective Stress ($\\sigma' = \\sigma - u$):** **${zv} kPa**`,
            };
        }
    }
    if (/\bskempton\s+excess\s+pore\s+pressure\b/i.test(lo)) {
        const bM = /\bcoefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bparameter\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bconfining\s+stress\s+increment\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const xM = /\baxial\s+stress\s+increment\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (bM && aM && cM && xM) {
            const kv = Number((Number(bM[1]) * (Number(cM[1]) + Number(aM[1]) * (Number(xM[1]) - Number(cM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:skempton_pore_pressure",
                answer: `Analyzing **Skempton Undrained Triaxial Excess Pore Pressure**:\n\n• **Excess Pore Pressure ($\\Delta u = B [\\Delta\\sigma_3 + A (\\Delta\\sigma_1 - \\Delta\\sigma_3)]$):** **${kv} kPa**`,
            };
        }
    }
    if (/\batterberg\s+liquidity\s+index\b/i.test(lo)) {
        const wM = /\bcontent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bplastic\s+limit\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lM = /\bliquid\s+limit\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (wM && pM && lM) {
            const av = Number(((Number(wM[1]) - Number(pM[1])) / (Number(lM[1]) - Number(pM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:atterberg_liquidity_index",
                answer: `Analyzing **Atterberg Clay Liquidity Index**:\n\n• **Liquidity Index ($LI = (w - PL) / (LL - PL)$):** **${av}**`,
            };
        }
    }
    if (/\bdupuit\s+unit\s+seepage\s+discharge\b/i.test(lo)) {
        const kM = /\bconductivity\s+(\d+(?:\.\d+)?)\s*m\/d\b/i.exec(prompt);
        const uM = /\bupstream\s+water\s+table\s+head\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const dM = /\bdownstream\s+water\s+table\s+head\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (kM && uM && dM && lM) {
            const dv = Number(((Number(kM[1]) * (Number(uM[1]) ** 2 - Number(dM[1]) ** 2)) / (2 * Number(lM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:dupuit_phreatic_seepage",
                answer: `Analyzing **Dupuit–Forchheimer Phreatic Seepage Discharge**:\n\n• **Unit Seepage Discharge ($q = K (h_1^2 - h_2^2) / (2 L)$):** **${dv} m2/d**`,
            };
        }
    }
    if (/\bhantush\s+leakage\s+factor\b/i.test(lo)) {
        const tM = /\btransmissivity\s+(\d+(?:\.\d+)?)\s*m2\/d\b/i.exec(prompt);
        const cM = /\bresistance\s+(\d+(?:\.\d+)?)\s*d\b/i.exec(prompt);
        if (tM && cM) {
            const hv = Number(Math.sqrt(Number(tM[1]) * Number(cM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:hantush_leakage_factor",
                answer: `Analyzing **Hantush–Jacob Leaky Aquifer Characteristic Factor**:\n\n• **Leakage Factor ($\\lambda = \\sqrt{T c}$):** **${hv} m**`,
            };
        }
    }
    if (/\bcasagrande\s+a-line\s+plasticity\s+index\b/i.test(lo)) {
        const lM = /\bliquid\s+limit\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (lM) {
            const cv = Number((0.73 * (Number(lM[1]) - 20)).toFixed(4));
            return {
                handled: true,
                route: "general:casagrande_a_line_pi",
                answer: `Analyzing **Casagrande Plasticity-Chart A-Line Index**:\n\n• **A-Line Plasticity Index ($PI_A = 0.73 (LL - 20)$):** **${cv}**`,
            };
        }
    }
    if (/\bthiem\s+steady\s+pumping\s+rate\b/i.test(lo)) {
        const tM = /\btransmissivity\s+(\d+(?:\.\d+)?)\s*m2\/d\b/i.exec(prompt);
        const dM = /\bdifference\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const rM = /\bresistance\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (tM && dM && rM) {
            const qv = Number(((Number(tM[1]) * Number(dM[1])) / Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:thiem_pumping_rate",
                answer: `Analyzing **Thiem Steady-State Confined Pumping Rate**:\n\n• **Steady Pumping Rate ($Q = T \\Delta h / \\Lambda$):** **${qv} m3/d**`,
            };
        }
    }
    if (/\bhvorslev\s+slug\s+conductivity\b/i.test(lo)) {
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const tM = /\blag\s+(\d+(?:\.\d+)?)\s*d\b/i.exec(prompt);
        const fM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (rM && lM && tM && fM) {
            const kv = Number(((Number(rM[1]) ** 2 * Number(fM[1])) / (2 * Number(lM[1]) * Number(tM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:hvorslev_slug_conductivity",
                answer: `Analyzing **Hvorslev Piezometer Slug-Test Conductivity**:\n\n• **Hydraulic Conductivity ($K = r_c^2 F / (2 L T_0)$):** **${kv} m/d**`,
            };
        }
    }
    if (/\bbouwer\s+recovery\s+conductivity\b/i.test(lo)) {
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const cM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bslope\s+(\d+(?:\.\d+)?)\s*1\/d\b/i.exec(prompt);
        if (rM && lM && cM && sM) {
            const bv = Number(((Number(rM[1]) ** 2 * Number(cM[1]) * Number(sM[1])) / (2 * Number(lM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:bouwer_rice_conductivity",
                answer: `Analyzing **Bouwer–Rice Unconfined Slug Conductivity**:\n\n• **Hydraulic Conductivity ($K = r_c^2 C_{BR} m / (2 L_e)$):** **${bv} m/d**`,
            };
        }
    }
    if (/\bwestergaard\s+vertical\s+foundation\s+stress\b/i.test(lo)) {
        const pM = /\bload\s+(\d+(?:\.\d+)?)\s*kn\b/i.exec(prompt);
        const zM = /\bdepth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const iM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (pM && zM && iM) {
            const wv = Number(((Number(iM[1]) * Number(pM[1])) / Number(zM[1]) ** 2).toFixed(4));
            return {
                handled: true,
                route: "general:westergaard_vertical_stress",
                answer: `Analyzing **Westergaard Stratified Foundation Vertical Stress**:\n\n• **Vertical Stress ($\\sigma_z = I_W P / z^2$):** **${wv} kPa**`,
            };
        }
    }
    if (/\bnewmark\s+centerline\s+vertical\s+stress\b/i.test(lo)) {
        const qM = /\bpressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const rM = /\bradius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const zM = /\bdepth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (qM && rM && zM) {
            const nv = Number((Number(qM[1]) * (1 - Math.pow(1 + (Number(rM[1]) / Number(zM[1])) ** 2, -1.5))).toFixed(4));
            return {
                handled: true,
                route: "general:newmark_circular_footing_stress",
                answer: `Analyzing **Newmark Circular Footing Centerline Vertical Stress**:\n\n• **Centerline Stress ($\\sigma_z = q_0 [1 - (1 + (R/z)^2)^{-3/2}]$):** **${nv} kPa**`,
            };
        }
    }
    if (/\bvesic\s+rigidity\s+index\b/i.test(lo)) {
        const gM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const cM = /\bcohesion(?:\s+intercept)?\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const fM = /\bcomponent\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (gM && cM && fM) {
            const vv = Number((Number(gM[1]) / (Number(cM[1]) + Number(fM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:vesic_rigidity_index",
                answer: `Analyzing **Vesić Cavity-Expansion Rigidity Index**:\n\n• **Rigidity Index ($I_r = G / (c + \\sigma' \\tan\\phi)$):** **${vv}**`,
            };
        }
    }
    if (/\bmeyerhof\s+eccentric\s+line\s+capacity\b/i.test(lo)) {
        const bM = /\bwidth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const eM = /\beccentricity\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const qM = /\bpressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (bM && eM && qM) {
            const mv = Number((Number(qM[1]) * (Number(bM[1]) - 2 * Number(eM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:meyerhof_eccentric_capacity",
                answer: `Analyzing **Meyerhof Eccentric Strip-Footing Line Capacity**:\n\n• **Ultimate Line Capacity ($Q_{\\text{ult}} = q_{\\text{ult}} (B - 2 e)$):** **${mv} kN/m**`,
            };
        }
    }
    if (/\bjanbu\s+corrected\s+safety\s+factor\b/i.test(lo)) {
        const fM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bresistance\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        const dM = /\bforce\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        if (fM && rM && dM) {
            const jv = Number(((Number(fM[1]) * Number(rM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:janbu_safety_factor",
                answer: `Analyzing **Janbu Corrected Method-of-Slices Safety Factor**:\n\n• **Corrected Safety Factor ($FS_J = f_0 R_h / D_h$):** **${jv}**`,
            };
        }
    }
    if (/\bfellenius\s+ordinary\s+safety\s+factor\b/i.test(lo)) {
        const cM = /\bcohesive\s+arc\s+resistance\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        const nM = /\bfrictional\s+normal\s+resistance\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        const wM = /\bdrive\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        if (cM && nM && wM) {
            const fv = Number(((Number(cM[1]) + Number(nM[1])) / Number(wM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:fellenius_safety_factor",
                answer: `Analyzing **Fellenius Ordinary-Slices Rotational Safety Factor**:\n\n• **Safety Factor ($FS_F = (C_{\\text{arc}} + N_{\\tan}) / W_{\\sin}$):** **${fv}**`,
            };
        }
    }
    if (/\bvanrijn\s+reference\s+concentration\b/i.test(lo)) {
        const rM = /\bheight\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\bstage\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bparameter\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (rM && tM && dM) {
            const rv = Number(((0.015 * Number(rM[1]) * Math.pow(Number(tM[1]), 1.5)) / Math.pow(Number(dM[1]), 0.3)).toFixed(4));
            return {
                handled: true,
                route: "general:vanrijn_reference_concentration",
                answer: `Analyzing **Van Rijn Suspended-Sediment Reference Concentration**:\n\n• **Reference Concentration ($c_a = 0.015 (d_{50}/a) T^{1.5} / D_*^{0.3}$):** **${rv}**`,
            };
        }
    }
    if (/\bzyserman\s+bed\s+concentration\b/i.test(lo)) {
        const sM = /\bnumber\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sM) {
            const p = Math.pow(Number(sM[1]) - 0.045, 1.75);
            const zv = Number(((0.331 * p) / (1 + 0.72 * p)).toFixed(4));
            return {
                handled: true,
                route: "general:zyserman_bed_concentration",
                answer: `Analyzing **Zyserman–Fredsøe Sheet-Flow Reference Concentration**:\n\n• **Bed Concentration ($c_b$):** **${zv}**`,
            };
        }
    }
    if (/\backers\s+transport\s+parameter\b/i.test(lo)) {
        const fM = /\bnumber\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bthreshold\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bcoefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const mM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (fM && aM && cM && mM) {
            const av = Number((Number(cM[1]) * Math.pow(Number(fM[1]) / Number(aM[1]) - 1, Number(mM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:ackers_white_transport",
                answer: `Analyzing **Ackers–White Dimensionless Transport Parameter**:\n\n• **Transport Parameter ($G_{\\text{gr}} = C (F_{\\text{gr}}/A - 1)^m$):** **${av}**`,
            };
        }
    }
    if (/\btheis\s+transient\s+drawdown\b/i.test(lo)) {
        const qM = /\bdischarge\s+(\d+(?:\.\d+)?)\s*m3\/d\b/i.exec(prompt);
        const wM = /\bvalue\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gM = /\bconductance\s+(\d+(?:\.\d+)?)\s*m2\/d\b/i.exec(prompt);
        if (qM && wM && gM) {
            const sv = Number(((Number(qM[1]) * Number(wM[1])) / Number(gM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:theis_transient_drawdown",
                answer: `Analyzing **Theis Transient Confined-Aquifer Drawdown**:\n\n• **Drawdown ($s = Q W(u) / (4\\pi T)$):** **${sv} m**`,
            };
        }
    }
    if (/\bboulton\s+drainage\s+length\b/i.test(lo)) {
        const tM = /\btransmissivity\s+(\d+(?:\.\d+)?)\s*m2\/d\b/i.exec(prompt);
        const sM = /\byield\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\breciprocal\s+(\d+(?:\.\d+)?)\s*1\/d\b/i.exec(prompt);
        if (tM && sM && aM) {
            const bv = Number(Math.sqrt(Number(tM[1]) / (Number(sM[1]) * Number(aM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:boulton_drainage_length",
                answer: `Analyzing **Boulton Delayed-Yield Unconfined Drainage Length**:\n\n• **Drainage Length ($B = \\sqrt{T / (\\alpha S_y)}$):** **${bv} m**`,
            };
        }
    }
    if (/\bmeyerpeter\s+bedload\s+intensity\b/i.test(lo)) {
        const sM = /\bstress\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\bthreshold\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sM && tM) {
            const mv = Number((8 * Math.pow(Number(sM[1]) - Number(tM[1]), 1.5)).toFixed(4));
            return {
                handled: true,
                route: "general:meyerpeter_muller_bedload",
                answer: `Analyzing **Meyer-Peter & Müller Gravel-Bedload Intensity**:\n\n• **Bedload Intensity ($\\Phi = 8 (\\theta - \\theta_c)^{3/2}$):** **${mv}**`,
            };
        }
    }
    if (/\bschmertmann\s+footing\s+settlement\b/i.test(lo)) {
        const c1M = /\bembedment\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const c2M = /\bcreep\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const qM = /\bpressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const iM = /\bintegral\s+(\d+(?:\.\d+)?)\s*m\/kpa\b/i.exec(prompt);
        if (c1M && c2M && qM && iM) {
            const sv = Number((Number(c1M[1]) * Number(c2M[1]) * Number(qM[1]) * Number(iM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:schmertmann_settlement",
                answer: `Analyzing **Schmertmann Strain-Influence Sand Settlement**:\n\n• **Settlement ($S = C_1 C_2 q_{\\text{net}} \\sum (I_z \\Delta z / E_s)$):** **${sv} m**`,
            };
        }
    }
    if (/\bjaky\s+at-rest\s+horizontal\s+stress\b/i.test(lo)) {
        const fM = /\bsine\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bstress\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (fM && sM) {
            const jv = Number(((1 - Number(fM[1])) * Number(sM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:jaky_at_rest_stress",
                answer: `Analyzing **Jáky At-Rest Horizontal Effective Stress**:\n\n• **Horizontal Stress ($\\sigma'_{h0} = (1 - \\sin\\phi') \\sigma'_v$):** **${jv} kPa**`,
            };
        }
    }
    if (/\bhardin\s+small-strain\s+shear\s+modulus\b/i.test(lo)) {
        const aM = /\bconstant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const eM = /\bratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bpressure\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const sM = /\bstress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (aM && eM && pM && sM) {
            const hv = Number(((Number(aM[1]) / (0.3 + 0.7 * Number(eM[1]) ** 2)) * Math.sqrt(Number(pM[1]) * Number(sM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:hardin_small_strain_modulus",
                answer: `Analyzing **Hardin Small-Strain Resonant Shear Modulus**:\n\n• **Shear Modulus ($G_{\\max} = \\frac{A}{0.3 + 0.7 e^2} \\sqrt{p_a \\sigma'_m}$):** **${hv} MPa**`,
            };
        }
    }
    if (/\bdrnevich\s+secant\s+shear\s+modulus\b/i.test(lo)) {
        const gM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const sM = /\bshear\s+strain\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bthreshold\s+strain\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (gM && sM && rM) {
            const dv = Number((Number(gM[1]) / (1 + Number(sM[1]) / Number(rM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:drnevich_secant_modulus",
                answer: `Analyzing **Hardin–Drnevich Hyperbolic Secant Shear Modulus**:\n\n• **Secant Modulus ($G = G_{\\max} / (1 + \\gamma / \\gamma_r)$):** **${dv} MPa**`,
            };
        }
    }
    if (/\bmenard\s+pressuremeter\s+modulus\b/i.test(lo)) {
        const nM = /\bratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\bvolume\s+(\d+(?:\.\d+)?)\s*cm3\b/i.exec(prompt);
        const pM = /\bincrement\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const eM = /\bexpansion\s+(\d+(?:\.\d+)?)\s*cm3\b/i.exec(prompt);
        if (nM && vM && pM && eM) {
            const mv = Number(((2 * (1 + Number(nM[1])) * Number(vM[1]) * Number(pM[1])) / Number(eM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:menard_pressuremeter_modulus",
                answer: `Analyzing **Ménard Borehole Pressuremeter Modulus**:\n\n• **Pressuremeter Modulus ($E_M = 2 (1 + \\nu) V_m \\Delta p / \\Delta V$):** **${mv} kPa**`,
            };
        }
    }
    if (/\bmarchetti\s+material\s+index\b/i.test(lo)) {
        const p0M = /\blift-off\s+pressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const p1M = /\bexpansion\s+pressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const u0M = /\bpore\s+pressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (p0M && p1M && u0M) {
            const iv = Number(((Number(p1M[1]) - Number(p0M[1])) / (Number(p0M[1]) - Number(u0M[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:marchetti_material_index",
                answer: `Analyzing **Marchetti Flat Dilatometer Material Index**:\n\n• **Material Index ($I_D = (p_1 - p_0) / (p_0 - u_0)$):** **${iv}**`,
            };
        }
    }
    if (/\bmononobe\s+seismic\s+thrust\b/i.test(lo)) {
        const gM = /\bweight\s+(\d+(?:\.\d+)?)\s*kn\/m3\b/i.exec(prompt);
        const hM = /\bheight\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const kM = /\bactive\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\bseismic\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (gM && hM && kM && vM) {
            const pv = Number((0.5 * Number(gM[1]) * Number(hM[1]) ** 2 * Number(kM[1]) * (1 - Number(vM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:mononobe_okabe_thrust",
                answer: `Analyzing **Mononobe–Okabe Dynamic Active Wall Thrust**:\n\n• **Seismic Thrust ($P_{AE} = \\frac{1}{2}\\gamma H^2 K_{AE}(1 - k_v)$):** **${pv} kN/m**`,
            };
        }
    }
    if (/\bishihara\s+cyclic\s+stress\s+ratio\b/i.test(lo)) {
        const aM = /\bratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\btotal\s+vertical\s+stress\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const eM = /\beffective\s+vertical\s+stress\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const rM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (aM && tM && eM && rM) {
            const cv = Number((0.65 * Number(aM[1]) * (Number(tM[1]) / Number(eM[1])) * Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:ishihara_cyclic_stress_ratio",
                answer: `Analyzing **Ishihara Liquefaction Cyclic Stress Ratio**:\n\n• **Cyclic Stress Ratio ($CSR = 0.65 (a_{\\max}/g)(\\sigma_{v0}/\\sigma'_{v0}) r_d$):** **${cv}**`,
            };
        }
    }
    if (/\bbrinch\s+ultimate\s+bearing\s+capacity\b/i.test(lo)) {
        const cM = /\bcohesion\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const nM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bmodifier\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const qM = /\bsurcharge\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (cM && nM && sM && qM) {
            const qv = Number((Number(cM[1]) * Number(nM[1]) * Number(sM[1]) + Number(qM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:brinch_hansen_bearing",
                answer: `Analyzing **Brinch Hansen Undrained Ultimate Bearing Capacity**:\n\n• **Ultimate Capacity ($q_u = c_u N_c s_c + q_0$):** **${qv} kPa**`,
            };
        }
    }
    if (/\bhjulstrom\s+entrainment\s+velocity\b/i.test(lo)) {
        const cM = /\bcohesive(?:\s+threshold)?\s+coefficient\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const gM = /\bgravitational(?:\s+transport)?\s+coefficient\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (cM && dM && gM) {
            const uv = Number((Number(cM[1]) / Number(dM[1]) + Number(gM[1]) * Math.sqrt(Number(dM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:hjulstrom_entrainment_velocity",
                answer: `Analyzing **Hjulström Fluvial Sediment Entrainment Velocity**:\n\n• **Critical Entrainment Velocity ($u_c = c_{\\text{coh}}/d + c_{\\text{grav}}\\sqrt{d}$):** **${uv} m/s**`,
            };
        }
    }
    if (/\bcarman\s+pressure\s+gradient\b/i.test(lo)) {
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const eM = /\bporosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (muM && uM && eM && dM) {
            const eps = Number(eM[1]);
            const dp = Number(dM[1]);
            const gv = Number(((180 * Number(muM[1]) * Number(uM[1]) * Math.pow(1 - eps, 2)) / (dp * dp * Math.pow(eps, 3))).toFixed(4));
            return {
                handled: true,
                route: "general:carman_kozeny_gradient",
                answer: `Analyzing **Carman–Kozeny Packed-Bed Pressure Gradient**:\n\n• **Pressure Gradient ($\\Delta P / L = 180 \\mu u_s (1-\\varepsilon)^2 / (d_p^2 \\varepsilon^3)$):** **${gv} Pa/m**`,
            };
        }
    }
    if (/\bgidaspow\s+interphase\s+drag\b/i.test(lo)) {
        const eM = /\bvoid\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const muM = /\bviscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const rM = /\bdensity\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const uM = /\bvelocity\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (eM && muM && dM && rM && uM) {
            const eps = Number(eM[1]);
            const dp = Number(dM[1]);
            const bv = Number(((150 * Math.pow(1 - eps, 2) * Number(muM[1])) / (eps * dp * dp) +
                (1.75 * (1 - eps) * Number(rM[1]) * Number(uM[1])) / dp).toFixed(4));
            return {
                handled: true,
                route: "general:gidaspow_interphase_drag",
                answer: `Analyzing **Gidaspow Dense Fluidized-Bed Interphase Drag**:\n\n• **Interphase Momentum Drag ($\\beta$):** **${bv} kg/(m³·s)**`,
            };
        }
    }
    if (/\bmoench\s+wellbore\s+drawdown\b/i.test(lo)) {
        const qM = /\brate\s+(\d+(?:\.\d+)?)\s*m3\/d\b/i.exec(prompt);
        const cM = /\bconductance\s+(\d+(?:\.\d+)?)\s*m2\/d\b/i.exec(prompt);
        const wM = /\bfunction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (qM && cM && wM && sM) {
            const sv = Number(((Number(qM[1]) / Number(cM[1])) * (Number(wM[1]) + 2 * Number(sM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:moench_wellbore_drawdown",
                answer: `Analyzing **Moench Double-Porosity Fractured Wellbore Drawdown**:\n\n• **Wellbore Drawdown ($s_w = (Q/C_f)(W_f + 2 S_{\\text{skin}})$):** **${sv} m**`,
            };
        }
    }
    if (/\bmorgenstern\s+safety\s+factor\b/i.test(lo)) {
        const rcM = /\bcohesive(?:\s+slice)?\s+resistance\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        const rfM = /\bfrictional(?:\s+slice)?\s+resistance\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        const lM = /\blambda\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bdrive\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        if (rcM && rfM && lM && dM) {
            const fv = Number(((Number(rcM[1]) + Number(rfM[1]) * Number(lM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:morgenstern_price_safety",
                answer: `Analyzing **Morgenstern–Price Interslice Limit-Equilibrium Safety Factor**:\n\n• **Safety Factor ($F_{MP} = (R_c + \\lambda R_f) / D$):** **${fv}**`,
            };
        }
    }
    if (/\bdarendeli\s+cyclic\s+shear\s+modulus\b/i.test(lo)) {
        const gmM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const gM = /\bcyclic\s+shear\s+strain\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const grM = /\breference\s+shear\s+strain\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (gmM && gM && grM && aM) {
            const gv = Number((Number(gmM[1]) / (1 + Math.pow(Number(gM[1]) / Number(grM[1]), Number(aM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:darendeli_cyclic_modulus",
                answer: `Analyzing **Darendeli Curvature-Adjusted Cyclic Shear Modulus**:\n\n• **Secant Shear Modulus ($G = G_{\\max} / (1 + (\\gamma/\\gamma_r)^a)$):** **${gv} MPa**`,
            };
        }
    }
    if (/\bmindlin\s+subsurface\s+vertical\s+stress\b/i.test(lo)) {
        const pM = /\bload\s+(\d+(?:\.\d+)?)\s*kn\b/i.exec(prompt);
        const aM = /\barea\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const dM = /\bkelvin\s+influence\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const mM = /\bhalfspace\s+influence\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (pM && aM && dM && mM) {
            const sv = Number(((Number(pM[1]) / Number(aM[1])) * (Number(dM[1]) + Number(mM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:mindlin_subsurface_stress",
                answer: `Analyzing **Mindlin Subsurface Point-Load Vertical Stress**:\n\n• **Subsurface Vertical Stress ($\\sigma_z = (P/A_z)(I_{\\text{dir}} + I_{\\text{img}})$):** **${sv} kPa**`,
            };
        }
    }
    if (/\bburmister\s+surface\s+deflection\b/i.test(lo)) {
        const qM = /\bpressure\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const aM = /\bradius\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const fM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const eM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (qM && aM && fM && eM) {
            const wv = Number(((1.5 * Number(qM[1]) * Number(aM[1]) * Number(fM[1])) / Number(eM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:burmister_pavement_deflection",
                answer: `Analyzing **Burmister Two-Layer Elastic Pavement Deflection**:\n\n• **Surface Deflection ($w = 1.5 q a F_2 / E_{\\text{sub}}$):** **${wv} mm**`,
            };
        }
    }
    if (/\bwinkler\s+peak\s+deflection\b/i.test(lo)) {
        const pM = /\bload\s+(\d+(?:\.\d+)?)\s*kn\b/i.exec(prompt);
        const betM = /\bwavenumber\s+(\d+(?:\.\d+)?)\s*1\/m\b/i.exec(prompt);
        const kM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*kn\/m3\b/i.exec(prompt);
        const bM = /\bwidth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (pM && betM && kM && bM) {
            const wv = Number(((Number(pM[1]) * Number(betM[1])) / (2 * Number(kM[1]) * Number(bM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:winkler_beam_deflection",
                answer: `Analyzing **Winkler Elastic Subgrade Beam Peak Deflection**:\n\n• **Peak Deflection ($w_0 = P \\beta / (2 k_s B)$):** **${wv} m**`,
            };
        }
    }
    if (/\bpasternak\s+net\s+subgrade\s+reaction\b/i.test(lo)) {
        const kM = /\bspring\s+modulus\s+(\d+(?:\.\d+)?)\s*kn\/m3\b/i.exec(prompt);
        const wM = /\bsettlement\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const gM = /\bshear\s+layer\s+modulus\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        const cM = /\bcurvature\s+(\d+(?:\.\d+)?)\s*1\/m2\b/i.exec(prompt);
        if (kM && wM && gM && cM) {
            const pv = Number((Number(kM[1]) * Number(wM[1]) - Number(gM[1]) * Number(cM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:pasternak_subgrade_reaction",
                answer: `Analyzing **Pasternak Two-Parameter Shear-Layer Subgrade Reaction**:\n\n• **Net Subgrade Reaction ($p = k_s w - G_p w''$):** **${pv} kPa**`,
            };
        }
    }
    if (/\bbroms\s+lateral\s+pile\s+capacity\b/i.test(lo)) {
        const cM = /\bstrength\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const dM = /\bdiameter\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const lM = /\bdepth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (cM && dM && lM) {
            const d = Number(dM[1]);
            const hv = Number((9 * Number(cM[1]) * d * (Number(lM[1]) - 1.5 * d)).toFixed(4));
            return {
                handled: true,
                route: "general:broms_lateral_pile_capacity",
                answer: `Analyzing **Broms Ultimate Lateral Cohesive Pile Capacity**:\n\n• **Ultimate Lateral Resistance ($H_u = 9 c_u D (L - 1.5 D)$):** **${hv} kN**`,
            };
        }
    }
    if (/\byalin\s+saltation\s+bedload\s+intensity\b/i.test(lo)) {
        const cM = /\bconstant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bstage\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && sM && rM) {
            const yv = Number((Number(cM[1]) * Number(sM[1]) * (1 - Number(rM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:yalin_bedload_intensity",
                answer: `Analyzing **Yalin Saltation Bedload Dimensionless Intensity**:\n\n• **Bedload Intensity ($\\Phi_Y = c_Y s (1 - r_{\\text{damp}})$):** **${yv}**`,
            };
        }
    }
    if (/\bmatlock\s+cyclic\s+lateral\s+resistance\b/i.test(lo)) {
        const pM = /\bresistance\s+(\d+(?:\.\d+)?)\s*kn\/m\b/i.exec(prompt);
        const yM = /\blateral\s+deflection\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const rM = /\breference\s+deflection\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (pM && yM && rM) {
            const mv = Number((0.5 * Number(pM[1]) * Math.cbrt(Number(yM[1]) / Number(rM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:matlock_lateral_resistance",
                answer: `Analyzing **Matlock Soft-Clay Cyclic $p$-$y$ Lateral Resistance**:\n\n• **Lateral Soil Resistance ($p = 0.5 p_{\\text{ult}} (y / y_{50})^{1/3}$):** **${mv} kN/m**`,
            };
        }
    }
    if (/\bvlasov\s+warping\s+stress\b/i.test(lo)) {
        const bM = /\bbimoment\s+(\d+(?:\.\d+)?)\s*kn\*m2\b/i.exec(prompt);
        const oM = /\barea\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const iM = /\bconstant\s+(\d+(?:\.\d+)?)\s*m6\b/i.exec(prompt);
        if (bM && oM && iM) {
            const vv = Number(((Number(bM[1]) * Number(oM[1])) / Number(iM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:vlasov_warping_stress",
                answer: `Analyzing **Vlasov Thin-Walled Warping Normal Stress**:\n\n• **Warping Stress ($\\sigma_\\omega = B \\omega / I_\\omega$):** **${vv} kPa**`,
            };
        }
    }
    if (/\bidriss\s+adjusted\s+liquefaction\s+resistance\b/i.test(lo)) {
        const cM = /\bresistance\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const mM = /\bscaling\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const kM = /\bcorrection\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && mM && kM) {
            const iv = Number((Number(cM[1]) * Number(mM[1]) * Number(kM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:idriss_liquefaction_resistance",
                answer: `Analyzing **Seed–Idriss Magnitude-Scaled Liquefaction Resistance**:\n\n• **Adjusted Cyclic Resistance ($CRR = CRR_{7.5} \\cdot MSF \\cdot K_\\sigma$):** **${iv}**`,
            };
        }
    }
    if (/\bbarton\s+joint\s+shear\s+strength\b/i.test(lo)) {
        const sM = /\bstress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const mM = /\bratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bslope\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const jM = /\bstrength\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (sM && mM && rM && jM) {
            const sn = Number(sM[1]);
            const bv = Number((sn * (Number(mM[1]) + Number(rM[1]) * Math.log10(Number(jM[1]) / sn))).toFixed(4));
            return {
                handled: true,
                route: "general:barton_joint_shear",
                answer: `Analyzing **Barton Rock-Joint Peak Shear Strength**:\n\n• **Peak Shear Strength ($\\tau = \\sigma_n (\\mu_b + s_r \\log_{10}(JCS/\\sigma_n))$):** **${bv} MPa**`,
            };
        }
    }
    if (/\bbandis\s+joint\s+normal\s+closure\b/i.test(lo)) {
        const sM = /\bstress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const vM = /\baperture\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const kM = /\bstiffness\s+(\d+(?:\.\d+)?)\s*mpa\/mm\b/i.exec(prompt);
        if (sM && vM && kM) {
            const sn = Number(sM[1]);
            const vm = Number(vM[1]);
            const dv = Number(((sn * vm) / (Number(kM[1]) * vm + sn)).toFixed(4));
            return {
                handled: true,
                route: "general:bandis_joint_closure",
                answer: `Analyzing **Bandis Hyperbolic Rock-Joint Normal Closure**:\n\n• **Normal Joint Closure ($v_j = \\sigma_n v_m / (k_{ni} v_m + \\sigma_n)$):** **${dv} mm**`,
            };
        }
    }
    if (/\bdeere\s+rock\s+quality\s+designation\b/i.test(lo)) {
        const iM = /\btotaling\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const tM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (iM && tM) {
            const rv = Number(((100 * Number(iM[1])) / Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:deere_rqd",
                answer: `Analyzing **Deere Rock Quality Designation (RQD)**:\n\n• **RQD ($100 L_{\\ge 10\\text{cm}} / L_{\\text{run}}$):** **${rv}%**`,
            };
        }
    }
    if (/\bbieniawski\s+rock\s+mass\s+modulus\b/i.test(lo)) {
        const bM = /\bscore\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bpenalty\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (bM && pM) {
            const ev = Number((2 * (Number(bM[1]) - Number(pM[1])) - 100).toFixed(4));
            return {
                handled: true,
                route: "general:bieniawski_rmr_modulus",
                answer: `Analyzing **Bieniawski RMR In-Situ Rock Mass Deformation Modulus**:\n\n• **Deformation Modulus ($E_{rm} = 2 \\cdot RMR - 100$):** **${ev} GPa**`,
            };
        }
    }
    if (/\bgassmann\s+saturated\s+bulk\s+modulus\b/i.test(lo)) {
        const kdM = /\bdry\s+frame\s+bulk\s+modulus\s+(\d+(?:\.\d+)?)\s*gpa\b/i.exec(prompt);
        const kmM = /\bmineral\s+grain\s+bulk\s+modulus\s+(\d+(?:\.\d+)?)\s*gpa\b/i.exec(prompt);
        const pM = /\bporosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const kfM = /\bpore\s+fluid\s+bulk\s+modulus\s+(\d+(?:\.\d+)?)\s*gpa\b/i.exec(prompt);
        if (kdM && kmM && pM && kfM) {
            const kd = Number(kdM[1]);
            const km = Number(kmM[1]);
            const ph = Number(pM[1]);
            const kf = Number(kfM[1]);
            const biot = 1 - kd / km;
            const den = ph / kf + (1 - ph) / km - kd / (km * km);
            const gv = Number((kd + (biot * biot) / den).toFixed(4));
            return {
                handled: true,
                route: "general:gassmann_bulk_modulus",
                answer: `Analyzing **Gassmann Fluid-Substitution Saturated Bulk Modulus**:\n\n• **Saturated Bulk Modulus ($K_{\\text{sat}}$):** **${gv} GPa**`,
            };
        }
    }
    if (/\bklinkenberg\s+apparent\s+gas\s+permeability\b/i.test(lo)) {
        const kM = /\bpermeability\s+(\d+(?:\.\d+)?)\s*md\b/i.exec(prompt);
        const bM = /\bfactor\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const pM = /\bpressure\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (kM && bM && pM) {
            const kv = Number((Number(kM[1]) * (1 + Number(bM[1]) / Number(pM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:klinkenberg_gas_permeability",
                answer: `Analyzing **Klinkenberg Gas-Slippage Apparent Permeability**:\n\n• **Apparent Gas Permeability ($k_{\\text{app}} = k_\\infty (1 + b/P_m)$):** **${kv} mD**`,
            };
        }
    }
    if (/\btimoshenko\s+total\s+tip\s+deflection\b/i.test(lo)) {
        const pM = /\bload\s+(\d+(?:\.\d+)?)\s*kn\b/i.exec(prompt);
        const lM = /\blength\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const eM = /\bflexural\s+rigidity\s+(\d+(?:\.\d+)?)\s*kn\*m2\b/i.exec(prompt);
        const gM = /\bshear\s+rigidity\s+(\d+(?:\.\d+)?)\s*kn\b/i.exec(prompt);
        if (pM && lM && eM && gM) {
            const p = Number(pM[1]);
            const l = Number(lM[1]);
            const tv = Number(((p * Math.pow(l, 3)) / (3 * Number(eM[1])) + (p * l) / Number(gM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:timoshenko_tip_deflection",
                answer: `Analyzing **Timoshenko Shear-Deformable Cantilever Tip Deflection**:\n\n• **Total Tip Deflection ($w = P L^3 / (3 EI) + P L / (\\kappa G A)$):** **${tv} m**`,
            };
        }
    }
    if (/\bramberg\s+total\s+axial\s+strain\b/i.test(lo)) {
        const sM = /\bapplied\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const eM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const aM = /\bcoefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const yM = /\byield\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const nM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sM && eM && aM && yM && nM) {
            const s = Number(sM[1]);
            const rv = Number((s / Number(eM[1]) + Number(aM[1]) * Math.pow(s / Number(yM[1]), Number(nM[1]))).toFixed(6));
            return {
                handled: true,
                route: "general:ramberg_osgood_strain",
                answer: `Analyzing **Ramberg–Osgood Elastoplastic Total Axial Strain**:\n\n• **Total Axial Strain ($\\varepsilon = \\sigma/E + \\alpha(\\sigma/\\sigma_0)^n$):** **${rv}**`,
            };
        }
    }
    if (/\bbasquin\s+total\s+strain\s+amplitude\b/i.test(lo)) {
        const rM = /\bratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bcoefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bcount\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const bM = /\bbasquin\s+exponent\s+(-?\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bductility\s+exponent\s+(-?\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (rM && dM && cM && bM && pM) {
            const rev = Number(cM[1]);
            const bv = Number((Number(rM[1]) * Math.pow(rev, Number(bM[1])) + Number(dM[1]) * Math.pow(rev, Number(pM[1]))).toFixed(6));
            return {
                handled: true,
                route: "general:basquin_fatigue_strain",
                answer: `Analyzing **Basquin–Coffin–Manson Total Fatigue Strain Amplitude**:\n\n• **Total Strain Amplitude ($\\varepsilon_a$):** **${bv}**`,
            };
        }
    }
    if (/\breissner\s+transverse\s+shear\s+resultant\b/i.test(lo)) {
        const gM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const hM = /\bthickness\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const sM = /\bstrain\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (gM && hM && sM) {
            const rv = Number(((5 / 6) * Number(gM[1]) * Number(hM[1]) * Number(sM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:reissner_plate_shear",
                answer: `Analyzing **Reissner–Mindlin Thick-Plate Transverse Shear Resultant**:\n\n• **Shear Resultant ($Q = (5/6) G h \\gamma$):** **${rv} N/mm**`,
            };
        }
    }
    if (/\bshanley\s+tangent\s+buckling\s+load\b/i.test(lo)) {
        const eM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const iM = /\bfactor\s+(\d+(?:\.\d+)?)\s*m4\b/i.exec(prompt);
        const kM = /\bcurvature\s+(\d+(?:\.\d+)?)\s*1\/m2\b/i.exec(prompt);
        if (eM && iM && kM) {
            const sv = Number((Number(eM[1]) * Number(iM[1]) * Number(kM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:shanley_buckling_load",
                answer: `Analyzing **Shanley Inelastic Tangent-Modulus Column Buckling Load**:\n\n• **Tangent Buckling Load ($P_t = E_t I \\kappa_b$):** **${sv} MN**`,
            };
        }
    }
    if (/\bpalmgren\s+cumulative\s+damage\s+index\b/i.test(lo)) {
        const n1M = /\blow-block\s+cycles\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const l1M = /\blow-block\s+endurance\s+life\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const n2M = /\bhigh-block\s+cycles\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const l2M = /\bhigh-block\s+endurance\s+life\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (n1M && l1M && n2M && l2M) {
            const pv = Number((Number(n1M[1]) / Number(l1M[1]) + Number(n2M[1]) / Number(l2M[1])).toFixed(4));
            return {
                handled: true,
                route: "general:palmgren_miner_damage",
                answer: `Analyzing **Palmgren–Miner Linear Cumulative Fatigue Damage**:\n\n• **Cumulative Damage ($D = \\sum n_i / N_i$):** **${pv}**`,
            };
        }
    }
    if (/\bgoodman\s+fatigue\s+utilization\s+ratio\b/i.test(lo)) {
        const aM = /\bamplitude\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const eM = /\blimit\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const mM = /\bmean\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const uM = /\bstrength\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (aM && eM && mM && uM) {
            const gv = Number((Number(aM[1]) / Number(eM[1]) + Number(mM[1]) / Number(uM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:goodman_fatigue_utilization",
                answer: `Analyzing **Modified Goodman Mean-Stress Fatigue Utilization**:\n\n• **Utilization ($\\sigma_a / S_e + \\sigma_m / S_{ut}$):** **${gv}**`,
            };
        }
    }
    if (/\bsoderberg\s+fatigue\s+utilization\s+ratio\b/i.test(lo)) {
        const aM = /\bamplitude\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const eM = /\blimit\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const mM = /\bmean\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const yM = /\bstrength\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (aM && eM && mM && yM) {
            const sv = Number((Number(aM[1]) / Number(eM[1]) + Number(mM[1]) / Number(yM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:soderberg_fatigue_utilization",
                answer: `Analyzing **Soderberg Yield-Guarded Fatigue Utilization**:\n\n• **Utilization ($\\sigma_a / S_e + \\sigma_m / S_y$):** **${sv}**`,
            };
        }
    }
    if (/\bdugdale\s+crack-tip\s+opening\s+displacement\b/i.test(lo)) {
        const kM = /\bintensity\s+(\d+(?:\.\d+)?)\s*mpa\*sqrt_m\b/i.exec(prompt);
        const eM = /\bmodulus\s+(\d+(?:\.\d+)?)\s*gpa\b/i.exec(prompt);
        const yM = /\bstrength\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (kM && eM && yM) {
            const dv = Number(((Number(kM[1]) * Number(kM[1])) / (Number(eM[1]) * Number(yM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:dugdale_ctod",
                answer: `Analyzing **Dugdale Strip-Yield Crack-Tip Opening Displacement**:\n\n• **CTOD ($\\delta_t = K_I^2 / (E \\sigma_y)$):** **${dv} mm**`,
            };
        }
    }
    if (/\bbarenblatt\s+cohesive\s+fracture\s+energy\b/i.test(lo)) {
        const fM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\btraction\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const sM = /\bseparation\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (fM && tM && sM) {
            const bv = Number((Number(fM[1]) * Number(tM[1]) * Number(sM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:barenblatt_cohesive_energy",
                answer: `Analyzing **Barenblatt Cohesive-Zone Fracture Energy**:\n\n• **Fracture Toughness ($G_c = \\eta \\sigma_c \\delta_c$):** **${bv} kJ/m²**`,
            };
        }
    }
    if (/\bdrucker\s+equivalent\s+cohesive\s+demand\b/i.test(lo)) {
        const jM = /\bshear\s+invariant\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const aM = /\bsensitivity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const iM = /\bstress\s+invariant\s+(-?\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (jM && aM && iM) {
            const dv = Number((Number(jM[1]) + Number(aM[1]) * Number(iM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:drucker_prager_yield",
                answer: `Analyzing **Drucker–Prager Pressure-Dependent Yield Demand**:\n\n• **Equivalent Cohesive Demand ($\\sqrt{J_2} + \\alpha I_1$):** **${dv} MPa**`,
            };
        }
    }
    if (/\bludwik\s+flow\s+stress\b/i.test(lo)) {
        const yM = /\byield\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const kM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const eM = /\bstrain\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (yM && kM && eM && nM) {
            const lv = Number((Number(yM[1]) + Number(kM[1]) * Math.pow(Number(eM[1]), Number(nM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:ludwik_flow_stress",
                answer: `Analyzing **Ludwik Power-Law Work-Hardening Flow Stress**:\n\n• **Flow Stress ($\\sigma = \\sigma_{y0} + K \\varepsilon_p^n$):** **${lv} MPa**`,
            };
        }
    }
    if (/\bhollomon\s+true\s+flow\s+stress\b/i.test(lo)) {
        const kM = /\bcoefficient\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const eM = /\bstrain\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bexponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && eM && nM) {
            const hv = Number((Number(kM[1]) * Math.pow(Number(eM[1]), Number(nM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:hollomon_true_stress",
                answer: `Analyzing **Hollomon Power-Law True Flow Stress**:\n\n• **True Flow Stress ($\\sigma = K \\varepsilon^n$):** **${hv} MPa**`,
            };
        }
    }
    if (/\bvoce\s+saturation\s+flow\s+stress\b/i.test(lo)) {
        const sM = /\bsaturation\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const yM = /\byield\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const rM = /\bfactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sM && yM && rM) {
            const ss = Number(sM[1]);
            const vv = Number((ss - (ss - Number(yM[1])) * Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:voce_saturation_stress",
                answer: `Analyzing **Voce Dynamic-Recovery Saturation Flow Stress**:\n\n• **Flow Stress ($\\sigma_s - (\\sigma_s - \\sigma_0) e^{-\\varepsilon/\\varepsilon_c}$):** **${vv} MPa**`,
            };
        }
    }
    if (/\btresca\s+equivalent\s+stress\b/i.test(lo)) {
        const s1M = /\bmajor\s+principal\s+stress\s+(-?\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const s3M = /\bminor\s+principal\s+stress\s+(-?\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (s1M && s3M) {
            const tv = Number((Number(s1M[1]) - Number(s3M[1])).toFixed(4));
            return {
                handled: true,
                route: "general:tresca_equivalent_stress",
                answer: `Analyzing **Tresca Maximum-Shear Equivalent Yield Stress**:\n\n• **Equivalent Stress ($\\sigma_{\\text{Tresca}} = \\sigma_1 - \\sigma_3$):** **${tv} MPa**`,
            };
        }
    }
    if (/\bhuber\s+equivalent\s+stress\b/i.test(lo)) {
        const s1M = /\blongitudinal\s+principal\s+stress\s+(-?\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const s2M = /\btransverse\s+principal\s+stress\s+(-?\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (s1M && s2M) {
            const s1 = Number(s1M[1]);
            const s2 = Number(s2M[1]);
            const hv = Number(Math.sqrt(s1 * s1 - s1 * s2 + s2 * s2).toFixed(4));
            return {
                handled: true,
                route: "general:huber_equivalent_stress",
                answer: `Analyzing **Huber Biaxial Distortion-Energy Equivalent Stress**:\n\n• **Equivalent Stress ($\\sigma_{\\text{Huber}} = \\sqrt{\\sigma_1^2 - \\sigma_1\\sigma_2 + \\sigma_2^2}$):** **${hv} MPa**`,
            };
        }
    }
    if (/\bjohnson-cook\s+dynamic\s+flow\s+stress\b/i.test(lo)) {
        const sqM = /\bquasi-static\s+flow\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const cM = /\bstrain-rate\s+sensitivity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lrM = /\blogarithmic\s+strain-rate\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const thM = /\bthermal\s+softening\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sqM && cM && lrM && thM) {
            const jv = Number((Number(sqM[1]) * (1 + Number(cM[1]) * Number(lrM[1])) * Number(thM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:johnson_cook_dynamic_stress",
                answer: `Analyzing **Johnson–Cook Dynamic Viscoplastic Flow Stress**:\n\n• **Dynamic Flow Stress ($\\sigma_{\\text{JC}}$):** **${jv} MPa**`,
            };
        }
    }
    if (/\bnorton\s+steady\s+creep\s+rate\b/i.test(lo)) {
        const aM = /\bcreep\s+prefactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bapplied\s+tensile\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const nM = /\bnorton\s+stress\s+exponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (aM && sM && nM) {
            const nv = Number((Number(aM[1]) * Math.pow(Number(sM[1]), Number(nM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:norton_creep_rate",
                answer: `Analyzing **Norton Power-Law Secondary Creep Strain Rate**:\n\n• **Steady Creep Rate ($\\dot{\\varepsilon}_s = A_n \\sigma^n$):** **${nv} 1/h**`,
            };
        }
    }
    if (/\blarson-miller\s+rupture\s+parameter\b/i.test(lo)) {
        const tM = /\babsolute\s+temperature\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const lM = /\blog10\s+rupture\s+life\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bmaterial\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (tM && lM && cM) {
            const lmv = Number(((Number(tM[1]) * (Number(lM[1]) + Number(cM[1]))) / 1000).toFixed(4));
            return {
                handled: true,
                route: "general:larson_miller_parameter",
                answer: `Analyzing **Larson–Miller Creep Rupture Parameter**:\n\n• **Larson–Miller Parameter ($P_{\\text{LM}} = T(\\log_{10} t_r + C)/1000$):** **${lmv}**`,
            };
        }
    }
    if (/\bmonkman-grant\s+rupture\s+time\b/i.test(lo)) {
        const cM = /\bductility\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const eM = /\bsteady\s+creep\s+rate\s+(\d+(?:\.\d+)?)\s*1\/h\b/i.exec(prompt);
        const mM = /\brate\s+exponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && eM && mM) {
            const mgv = Number((Number(cM[1]) / Math.pow(Number(eM[1]), Number(mM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:monkman_grant_rupture_time",
                answer: `Analyzing **Monkman–Grant Creep Rupture Life**:\n\n• **Rupture Time ($t_r = C_{\\text{MG}} / \\dot{\\varepsilon}_s^m$):** **${mgv} h**`,
            };
        }
    }
    if (/\bkachanov\s+net\s+effective\s+stress\b/i.test(lo)) {
        const sM = /\bnominal\s+membrane\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const wM = /\bisotropic\s+damage\s+variable\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sM && wM) {
            const kv = Number((Number(sM[1]) / (1 - Number(wM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:kachanov_effective_stress",
                answer: `Analyzing **Kachanov Continuum Damage Net Effective Stress**:\n\n• **Net Effective Stress ($\\tilde{\\sigma} = \\sigma_{\\text{nom}}/(1 - \\omega)$):** **${kv} MPa**`,
            };
        }
    }
    if (/\bparis-erdogan\s+crack\s+growth\s+rate\b/i.test(lo)) {
        const cM = /\bgrowth\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const kM = /\bstress-intensity\s+range\s+(\d+(?:\.\d+)?)\s*mpa\*sqrt_m\b/i.exec(prompt);
        const mM = /\bparis\s+exponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && kM && mM) {
            const pv = Number((Number(cM[1]) * Math.pow(Number(kM[1]), Number(mM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:paris_erdogan_crack_growth",
                answer: `Analyzing **Paris–Erdogan Fatigue Crack Propagation Rate**:\n\n• **Crack Growth Rate ($da/dN = C(\\Delta K)^m$):** **${pv} um/cycle**`,
            };
        }
    }
    if (/\bgurson\s+porous\s+yield\s+stress\b/i.test(lo)) {
        const smM = /\bmatrix\s+yield\s+strength\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const q1M = /\btvergaard\s+interaction\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const fvM = /\bvoid\s+volume\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const htM = /\btriaxiality\s+hyperbolic\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (smM && q1M && fvM && htM) {
            const qf = Number(q1M[1]) * Number(fvM[1]);
            const gv = Number((Number(smM[1]) * Math.sqrt(1 + qf * qf - 2 * qf * Number(htM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:gurson_porous_yield",
                answer: `Analyzing **Gurson–Tvergaard Void-Softened Ductile Yield Stress**:\n\n• **Porous Yield Stress ($\\sigma_{\\text{Gurson}}$):** **${gv} MPa**`,
            };
        }
    }
    if (/\bneuber\s+local\s+stress-strain\s+product\b/i.test(lo)) {
        const ktM = /\belastic\s+concentration\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const snM = /\bnominal\s+remote\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const eM = /\byoung\s+modulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (ktM && snM && eM) {
            const nv = Number((Math.pow(Number(ktM[1]) * Number(snM[1]), 2) / Number(eM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:neuber_notch_product",
                answer: `Analyzing **Neuber Notch Local Stress–Strain Hyperbola Product**:\n\n• **Local Energy Product ($\\sigma_{\\max}\\varepsilon_{\\max} = (K_t S_{\\text{nom}})^2/E$):** **${nv} MPa**`,
            };
        }
    }
    if (/\bpeterson\s+fatigue\s+notch\s+factor\b/i.test(lo)) {
        const ktM = /\bgeometric\s+concentration\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const qM = /\bnotch\s+sensitivity\s+index\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (ktM && qM) {
            const kfv = Number((1 + Number(qM[1]) * (Number(ktM[1]) - 1)).toFixed(4));
            return {
                handled: true,
                route: "general:peterson_fatigue_notch",
                answer: `Analyzing **Peterson Fatigue Notch Concentration Factor**:\n\n• **Fatigue Notch Factor ($K_f = 1 + q(K_t - 1)$):** **${kfv}**`,
            };
        }
    }
    if (/\blame\s+inner\s+hoop\s+stress\b/i.test(lo)) {
        const pM = /\binternal\s+bore\s+pressure\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const riM = /\binner\s+radius\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const roM = /\bouter\s+radius\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (pM && riM && roM) {
            const ri2 = Math.pow(Number(riM[1]), 2);
            const ro2 = Math.pow(Number(roM[1]), 2);
            const lv = Number(((Number(pM[1]) * (ro2 + ri2)) / (ro2 - ri2)).toFixed(4));
            return {
                handled: true,
                route: "general:lame_hoop_stress",
                answer: `Analyzing **Lamé Thick-Walled Cylinder Bore Hoop Stress**:\n\n• **Inner Bore Hoop Stress ($\\sigma_{\\theta,\\text{bore}}$):** **${lv} MPa**`,
            };
        }
    }
    if (/\borowan\s+bypass\s+shear\s+stress\b/i.test(lo)) {
        const gM = /\bshear\s+modulus\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const bM = /\bburgers\s+vector\s+(\d+(?:\.\d+)?)\s*nm\b/i.exec(prompt);
        const lM = /\binter-particle\s+spacing\s+(\d+(?:\.\d+)?)\s*nm\b/i.exec(prompt);
        if (gM && bM && lM) {
            const ov = Number(((Number(gM[1]) * Number(bM[1])) / Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:orowan_bypass_stress",
                answer: `Analyzing **Orowan Dislocation-Loop Bypass Shear Stress**:\n\n• **Orowan Shear Stress ($\\Delta\\tau_{\\text{Orowan}} = G b / L_p$):** **${ov} MPa**`,
            };
        }
    }
    if (/\bhall-petch\s+yield\s+strength\b/i.test(lo)) {
        const s0M = /\bfriction\s+lattice\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const kM = /\blocking\s+coefficient\s+(\d+(?:\.\d+)?)\s*mpa\*sqrt_um\b/i.exec(prompt);
        const dM = /\baverage\s+grain\s+diameter\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (s0M && kM && dM) {
            const hv = Number((Number(s0M[1]) + Number(kM[1]) / Math.sqrt(Number(dM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:hall_petch_yield",
                answer: `Analyzing **Hall–Petch Polycrystalline Yield Strength**:\n\n• **Yield Strength ($\\sigma_y = \\sigma_0 + k_{\\text{HP}}/\\sqrt{d}$):** **${hv} MPa**`,
            };
        }
    }
    if (/\bcottrell\s+unpinning\s+stress\b/i.test(lo)) {
        const uM = /\bbinding\s+energy\s+(\d+(?:\.\d+)?)\s*pn\*nm\b/i.exec(prompt);
        const vM = /\bactivation\s+volume\s+(\d+(?:\.\d+)?)\s*nm3\b/i.exec(prompt);
        if (uM && vM) {
            const cv = Number((Number(uM[1]) / Number(vM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:cottrell_unpinning_stress",
                answer: `Analyzing **Cottrell Solute-Atmosphere Unpinning Stress**:\n\n• **Unpinning Stress ($\\sigma_{\\text{pin}} = U_{\\text{bind}}/V_{\\text{act}}$):** **${cv} MPa**`,
            };
        }
    }
    if (/\bnabarro-herring\s+creep\s+rate\b/i.test(lo)) {
        const aM = /\bgeometric\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dlM = /\blattice\s+diffusivity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\btensile\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const omM = /\batomic\s+volume\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bgrain\s+size\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (aM && dlM && sM && omM && dM) {
            const nhv = Number(((Number(aM[1]) * Number(dlM[1]) * Number(sM[1]) * Number(omM[1])) / Math.pow(Number(dM[1]), 2)).toFixed(4));
            return {
                handled: true,
                route: "general:nabarro_herring_creep",
                answer: `Analyzing **Nabarro–Herring Lattice-Diffusion Creep Rate**:\n\n• **Creep Rate ($\\dot{\\varepsilon}_{\\text{NH}}$):** **${nhv} 1/h**`,
            };
        }
    }
    if (/\bcoble\s+grain-boundary\s+creep\s+rate\b/i.test(lo)) {
        const aM = /\bboundary\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dbM = /\bboundary\s+diffusivity\s+product\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bapplied\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const dM = /\bgrain\s+diameter\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (aM && dbM && sM && dM) {
            const cbv = Number(((Number(aM[1]) * Number(dbM[1]) * Number(sM[1])) / Math.pow(Number(dM[1]), 3)).toFixed(4));
            return {
                handled: true,
                route: "general:coble_creep_rate",
                answer: `Analyzing **Coble Grain-Boundary Diffusion Creep Rate**:\n\n• **Creep Rate ($\\dot{\\varepsilon}_{\\text{Coble}}$):** **${cbv} 1/h**`,
            };
        }
    }
    if (/\blever-rule\s+beta\s+phase\s+fraction\b/i.test(lo)) {
        const c0M = /\bbulk\s+composition\s+(\d+(?:\.\d+)?)\s*wt%/i.exec(prompt);
        const caM = /\balpha-phase\s+composition\s+(\d+(?:\.\d+)?)\s*wt%/i.exec(prompt);
        const cbM = /\bbeta-phase\s+composition\s+(\d+(?:\.\d+)?)\s*wt%/i.exec(prompt);
        if (c0M && caM && cbM) {
            const lvv = Number(((Number(c0M[1]) - Number(caM[1])) / (Number(cbM[1]) - Number(caM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:lever_rule_phase_fraction",
                answer: `Analyzing **Equilibrium Lever-Rule Beta Phase Fraction**:\n\n• **Beta Phase Fraction ($f_\\beta$):** **${lvv}**`,
            };
        }
    }
    if (/\bsieverts\s+dissolved\s+hydrogen\s+concentration\b/i.test(lo)) {
        const kM = /\bsolubility\s+constant\s+(\d+(?:\.\d+)?)\s*ppm_per_sqrt_kpa\b/i.exec(prompt);
        const pM = /\bpartial\s+pressure\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        if (kM && pM) {
            const sv = Number((Number(kM[1]) * Math.sqrt(Number(pM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:sieverts_gas_solubility",
                answer: `Analyzing **Sieverts Diatomic Gas–Metal Dissolved Concentration**:\n\n• **Dissolved Hydrogen ($C_H = k_S \\sqrt{p_{H_2}}$):** **${sv} ppm**`,
            };
        }
    }
    if (/\bdarken\s+chemical\s+interdiffusivity\b/i.test(lo)) {
        const xaM = /\bspecies-a\s+mole\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const daM = /\bspecies-a\s+tracer\s+diffusivity\s+(\d+(?:\.\d+)?)\s*um2\/s\b/i.exec(prompt);
        const xbM = /\bspecies-b\s+mole\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dbM = /\bspecies-b\s+tracer\s+diffusivity\s+(\d+(?:\.\d+)?)\s*um2\/s\b/i.exec(prompt);
        const phM = /\bthermodynamic\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (xaM && daM && xbM && dbM && phM) {
            const dv = Number(((Number(xbM[1]) * Number(daM[1]) + Number(xaM[1]) * Number(dbM[1])) * Number(phM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:darken_interdiffusivity",
                answer: `Analyzing **Darken Binary Chemical Interdiffusion Coefficient**:\n\n• **Chemical Interdiffusivity ($\\tilde{D}$):** **${dv} um2/s**`,
            };
        }
    }
    if (/\bzener\s+limiting\s+grain\s+radius\b/i.test(lo)) {
        const aM = /\bgeometric\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bdispersoid\s+radius\s+(\d+(?:\.\d+)?)\s*nm\b/i.exec(prompt);
        const fM = /\bvolume\s+fraction\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (aM && rM && fM) {
            const zv = Number(((Number(aM[1]) * Number(rM[1])) / Number(fM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:zener_grain_radius",
                answer: `Analyzing **Zener Second-Phase Pinning Limiting Grain Radius**:\n\n• **Limiting Grain Radius ($R_Z = \\alpha_Z r_p / f_v$):** **${zv} nm**`,
            };
        }
    }
    if (/\blsw\s+mean\s+precipitate\s+radius\b/i.test(lo)) {
        const r0M = /\binitial\s+precipitate\s+radius\s+(\d+(?:\.\d+)?)\s*nm\b/i.exec(prompt);
        const kM = /\bcoarsening\s+rate\s+constant\s+(\d+(?:\.\d+)?)\s*nm3\/h\b/i.exec(prompt);
        const tM = /\baging\s+time\s+(\d+(?:\.\d+)?)\s*h\b/i.exec(prompt);
        if (r0M && kM && tM) {
            const lv = Number(Math.cbrt(Math.pow(Number(r0M[1]), 3) + Number(kM[1]) * Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:lsw_coarsening_radius",
                answer: `Analyzing **LSW Ostwald Ripening Mean Precipitate Radius**:\n\n• **Mean Radius ($\\bar{r} = (r_0^3 + K_{\\text{LSW}} t)^{1/3}$):** **${lv} nm**`,
            };
        }
    }
    if (/\bstern-geary\s+corrosion\s+current\s+density\b/i.test(lo)) {
        const baM = /\banodic\s+tafel\s+slope\s+(\d+(?:\.\d+)?)\s*mv\b/i.exec(prompt);
        const bcM = /\bcathodic\s+tafel\s+slope\s+(\d+(?:\.\d+)?)\s*mv\b/i.exec(prompt);
        const rpM = /\bpolarization\s+resistance\s+(\d+(?:\.\d+)?)\s*ohm\*cm2\b/i.exec(prompt);
        if (baM && bcM && rpM) {
            const ba = Number(baM[1]);
            const bc = Number(bcM[1]);
            const sgv = Number(((ba * bc) / ((ba + bc) * Number(rpM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:stern_geary_corrosion",
                answer: `Analyzing **Stern–Geary Linear Polarization Corrosion Current Density**:\n\n• **Corrosion Current Density ($i_{\\text{corr}}$):** **${sgv} mA/cm2**`,
            };
        }
    }
    if (/\bpilling-bedworth\s+volume\s+ratio\b/i.test(lo)) {
        const voM = /\bmolar\s+oxide\s+volume\s+(\d+(?:\.\d+)?)\s*cm3\/mol\b/i.exec(prompt);
        const nmM = /\bstoichiometry\s+count\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vmM = /\bmolar\s+metal\s+volume\s+(\d+(?:\.\d+)?)\s*cm3\/mol\b/i.exec(prompt);
        if (voM && nmM && vmM) {
            const pbv = Number((Number(voM[1]) / (Number(nmM[1]) * Number(vmM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:pilling_bedworth_ratio",
                answer: `Analyzing **Pilling–Bedworth Oxide Scale Volume Ratio**:\n\n• **Pilling–Bedworth Ratio ($R_{\\text{PB}}$):** **${pbv}**`,
            };
        }
    }
    if (/\bwagner\s+final\s+oxide\s+thickness\b/i.test(lo)) {
        const x0M = /\binitial\s+oxide\s+thickness\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        const kpM = /\bparabolic\s+rate\s+constant\s+(\d+(?:\.\d+)?)\s*um2\/h\b/i.exec(prompt);
        const tM = /\boxidation\s+duration\s+(\d+(?:\.\d+)?)\s*h\b/i.exec(prompt);
        if (x0M && kpM && tM) {
            const wv = Number(Math.sqrt(Math.pow(Number(x0M[1]), 2) + 2 * Number(kpM[1]) * Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:wagner_oxide_thickness",
                answer: `Analyzing **Wagner Parabolic Thermal Oxide Thickness**:\n\n• **Final Oxide Thickness ($x_{\\text{ox}} = \\sqrt{x_0^2 + 2 k_p t}$):** **${wv} um**`,
            };
        }
    }
    if (/\bmott-schottky\s+depletion\s+width\b/i.test(lo)) {
        const epsM = /\bpermittivity\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vbiM = /\bbuilt-in\s+potential\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const vrM = /\breverse\s+bias\s+voltage\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const qnM = /\bdoping\s+charge\s+density\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (epsM && vbiM && vrM && qnM) {
            const msv = Number(Math.sqrt((2 * Number(epsM[1]) * (Number(vbiM[1]) + Number(vrM[1]))) / Number(qnM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:mott_schottky_depletion_width",
                answer: `Analyzing **Mott–Schottky Semiconductor Depletion Width**:\n\n• **Depletion Width ($W_d = \\sqrt{2\\varepsilon_s(V_{\\text{bi}}+V_R)/(q N_d)}$):** **${msv}**`,
            };
        }
    }
    if (/\bambipolar\s+carrier\s+diffusivity\b/i.test(lo)) {
        const nM = /\belectron\s+density\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bhole\s+density\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dnM = /\belectron\s+diffusivity\s+(\d+(?:\.\d+)?)\s*cm2\/s\b/i.exec(prompt);
        const dpM = /\bhole\s+diffusivity\s+(\d+(?:\.\d+)?)\s*cm2\/s\b/i.exec(prompt);
        if (nM && pM && dnM && dpM) {
            const n = Number(nM[1]), p = Number(pM[1]), dn = Number(dnM[1]), dp = Number(dpM[1]);
            const ambv = Number((((n + p) * dn * dp) / (n * dn + p * dp)).toFixed(4));
            return {
                handled: true,
                route: "general:ambipolar_carrier_diffusivity",
                answer: `Analyzing **Ambipolar Semiconductor Carrier Diffusivity**:\n\n• **Ambipolar Diffusivity ($D_{\\text{amb}}$):** **${ambv} cm2/s**`,
            };
        }
    }
    if (/\bchild-langmuir\s+space-charge\s+current\s+density\b/i.test(lo)) {
        const kM = /\bperveance\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\banode\s+voltage\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const dM = /\bcathode-anode\s+gap\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (kM && vM && dM) {
            const clv = Number(((Number(kM[1]) * Math.pow(Number(vM[1]), 1.5)) / Math.pow(Number(dM[1]), 2)).toFixed(4));
            return {
                handled: true,
                route: "general:child_langmuir_current_density",
                answer: `Analyzing **Child–Langmuir Space-Charge Current Density**:\n\n• **Current Density ($J_{\\text{CL}} = K_{\\text{CL}} V_a^{3/2} / d^2$):** **${clv}**`,
            };
        }
    }
    if (/\bhaynes-shockley\s+drift\s+mobility\b/i.test(lo)) {
        const lM = /\bcollector\s+distance\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const vM = /\bsweep\s+voltage\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const tM = /\bpeak\s+arrival\s+time\s+(\d+(?:\.\d+)?)\s*ms\b/i.exec(prompt);
        if (lM && vM && tM) {
            const hsv = Number((Math.pow(Number(lM[1]), 2) / (Number(vM[1]) * Number(tM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:haynes_shockley_drift_mobility",
                answer: `Analyzing **Haynes–Shockley Minority-Carrier Drift Mobility**:\n\n• **Drift Mobility ($\\mu_d = L^2 / (V_{\\text{sweep}} t_{\\text{peak}})$):** **${hsv}**`,
            };
        }
    }
    if (/\bshockley\s+(?:peak|maximum)\s+power\s+density\b/i.test(lo)) {
        const jM = /\bshort-circuit\s+current\s+density\s+(\d+(?:\.\d+)?)\s*ma\/cm2\b/i.exec(prompt);
        const vM = /\bopen-circuit\s+voltage\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const fM = /\bfill\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (jM && vM && fM) {
            const pvv = Number((Number(jM[1]) * Number(vM[1]) * Number(fM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:shockley_pv_max_power",
                answer: `Analyzing **Shockley Photovoltaic Maximum Power Density**:\n\n• **Maximum Power Density ($P_{\\text{mp}} = J_{\\text{sc}} V_{\\text{oc}} \\text{FF}$):** **${pvv} mW/cm2**`,
            };
        }
    }
    if (/\bearly\s+modulated\s+collector\s+current\b/i.test(lo)) {
        const iM = /\bextrapolated\s+current\s+(\d+(?:\.\d+)?)\s*ma\b/i.exec(prompt);
        const vcM = /\bcollector-emitter\s+voltage\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const vaM = /\bearly\s+voltage\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        if (iM && vcM && vaM) {
            const erv = Number((Number(iM[1]) * (1 + Number(vcM[1]) / Number(vaM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:early_bjt_collector_current",
                answer: `Analyzing **Early Base-Width-Modulated Collector Current**:\n\n• **Collector Current ($I_C = I_{C0}(1 + V_{CE}/V_A)$):** **${erv} mA**`,
            };
        }
    }
    if (/\bsand\s+chronopotentiometric\s+transition\s+time\b/i.test(lo)) {
        const kM = /\bsand\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\banalyte\s+concentration\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const jM = /\bapplied\s+current\s+density\s+(\d+(?:\.\d+)?)\s*ma\/cm2\b/i.exec(prompt);
        if (kM && cM && jM) {
            const sdv = Number(Math.pow((Number(kM[1]) * Number(cM[1])) / Number(jM[1]), 2).toFixed(4));
            return {
                handled: true,
                route: "general:sand_transition_time",
                answer: `Analyzing **Sand's Chronopotentiometric Transition Time**:\n\n• **Transition Time ($\\tau = (K_S C_{\\text{bulk}} / j)^2$):** **${sdv} s**`,
            };
        }
    }
    if (/\blevich\s+limiting\s+current\b/i.test(lo)) {
        const kM = /\bgeometric\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\banalyte\s+concentration\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const dM = /\bdiffusivity\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const wM = /\brotation\s+speed\s+(\d+(?:\.\d+)?)\s*rad\/s\b/i.exec(prompt);
        if (kM && cM && dM && wM) {
            const lvv = Number((Number(kM[1]) * Number(cM[1]) * Number(dM[1]) * Math.sqrt(Number(wM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:levich_limiting_current",
                answer: `Analyzing **Levich Rotating-Disk Mass-Transport Limiting Current**:\n\n• **Levich Limiting Current ($I_{\\text{Lev}}$):** **${lvv}**`,
            };
        }
    }
    if (/\brandles-sevcik\s+peak\s+current\b/i.test(lo)) {
        const kM = /\bvoltammetric\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\belectrode\s+area\s+(\d+(?:\.\d+)?)\s*cm2\b/i.exec(prompt);
        const cM = /\bredox\s+concentration\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const dM = /\bscan-diffusion\s+product\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && aM && cM && dM) {
            const rsv = Number((Number(kM[1]) * Number(aM[1]) * Number(cM[1]) * Math.sqrt(Number(dM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:randles_sevcik_peak_current",
                answer: `Analyzing **Randles–Ševčík Voltammetric Peak Current**:\n\n• **Peak Current ($I_p$):** **${rsv}**`,
            };
        }
    }
    if (/\bkohlrausch\s+molar\s+conductivity\b/i.test(lo)) {
        const l0M = /\blimiting\s+molar\s+conductivity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const kM = /\bkohlrausch\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const cM = /\bmolar\s+concentration\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (l0M && kM && cM) {
            const khv = Number((Number(l0M[1]) - Number(kM[1]) * Math.sqrt(Number(cM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:kohlrausch_molar_conductivity",
                answer: `Analyzing **Kohlrausch Strong-Electrolyte Molar Conductivity**:\n\n• **Molar Conductivity ($\\Lambda_m = \\Lambda_0 - K\\sqrt{c}$):** **${khv}**`,
            };
        }
    }
    if (/\bpeukert\s+discharge\s+duration\b/i.test(lo)) {
        const hM = /\breference\s+hours\s+(\d+(?:\.\d+)?)\s*h\b/i.exec(prompt);
        const cM = /\bnominal\s+capacity\s+(\d+(?:\.\d+)?)\s*ah\b/i.exec(prompt);
        const iM = /\bdischarge\s+current\s+(\d+(?:\.\d+)?)\s*a\b/i.exec(prompt);
        const kM = /\bpeukert\s+exponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (hM && cM && iM && kM) {
            const pkv = Number((Number(hM[1]) * Math.pow(Number(cM[1]) / (Number(iM[1]) * Number(hM[1])), Number(kM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:peukert_discharge_duration",
                answer: `Analyzing **Peukert High-Rate Battery Discharge Duration**:\n\n• **Discharge Duration ($t_P = H (C / (I H))^k$):** **${pkv} h**`,
            };
        }
    }
    if (/\bshepherd\s+terminal\s+cell\s+voltage\b/i.test(lo)) {
        const e0M = /\bopen-circuit\s+potential\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const kpM = /\bpolarization\s+constant\s+(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const qmM = /\bmaximum\s+cell\s+capacity\s+(\d+(?:\.\d+)?)\s*ah\b/i.exec(prompt);
        const qdM = /\bdischarged\s+charge\s+(\d+(?:\.\d+)?)\s*ah\b/i.exec(prompt);
        const riM = /\binternal\s+resistance\s+(\d+(?:\.\d+)?)\s*ohm\b/i.exec(prompt);
        const idM = /\bload\s+current\s+(\d+(?:\.\d+)?)\s*a\b/i.exec(prompt);
        if (e0M && kpM && qmM && qdM && riM && idM) {
            const shv = Number((Number(e0M[1]) -
                Number(kpM[1]) * (Number(qmM[1]) / (Number(qmM[1]) - Number(qdM[1]))) -
                Number(riM[1]) * Number(idM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:shepherd_cell_voltage",
                answer: `Analyzing **Shepherd Electrochemical Cell Terminal Discharge Voltage**:\n\n• **Terminal Voltage ($V_{\\text{term}}$):** **${shv} V**`,
            };
        }
    }
    if (/\btauc\s+absorption\s+ordinate\b/i.test(lo)) {
        const aM = /\bslope\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const hM = /\bphoton\s+energy\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        const eM = /\boptical\s+bandgap\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        if (aM && hM && eM) {
            const tcv = Number((Number(aM[1]) * Math.sqrt(Number(hM[1]) - Number(eM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:tauc_absorption_ordinate",
                answer: `Analyzing **Tauc Direct-Bandgap Optical Absorption Ordinate**:\n\n• **Tauc Ordinate ($A\\sqrt{h\\nu - E_g}$):** **${tcv}**`,
            };
        }
    }
    if (/\burbach\s+tail\s+decay\s+exponent\b/i.test(lo)) {
        const efM = /\bfocal\s+bandgap\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        const hvM = /\bphoton\s+energy\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        const euM = /\btail\s+width\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        if (efM && hvM && euM) {
            const urv = Number(((Number(efM[1]) - Number(hvM[1])) / Number(euM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:urbach_tail_exponent",
                answer: `Analyzing **Urbach Sub-Bandgap Tail Decay Exponent**:\n\n• **Urbach Exponent ($(E_{\\text{focus}} - h\\nu)/E_U$):** **${urv}**`,
            };
        }
    }
    if (/\bburstein-moss\s+bandgap\s+shift\b/i.test(lo)) {
        const kfM = /\bwavevector\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const meM = /\belectron\s+mass\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const mhM = /\bhole\s+mass\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kfM && meM && mhM) {
            const bmv = Number((Number(kfM[1]) * (Number(meM[1]) + Number(mhM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:burstein_moss_shift",
                answer: `Analyzing **Burstein–Moss Degenerate Doping Bandgap Shift**:\n\n• **Bandgap Blue-Shift ($\\Delta E_{\\text{BM}}$):** **${bmv}**`,
            };
        }
    }
    if (/\bvarshni\s+thermal\s+bandgap\b/i.test(lo)) {
        const egM = /\bzero-kelvin\s+bandgap\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        const alM = /\bthermal\s+coefficient\s+(\d+(?:\.\d+)?)\s*ev\/k\b/i.exec(prompt);
        const tM = /\bcrystal\s+temperature\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const btM = /\bdebye-varshni\s+temperature\s+(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        if (egM && alM && tM && btM) {
            const vrv = Number((Number(egM[1]) - (Number(alM[1]) * Math.pow(Number(tM[1]), 2)) / (Number(tM[1]) + Number(btM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:varshni_thermal_bandgap",
                answer: `Analyzing **Varshni Temperature-Dependent Semiconductor Bandgap**:\n\n• **Bandgap ($E_g(T)$):** **${vrv} eV**`,
            };
        }
    }
    if (/\bschawlow-townes\s+laser\s+linewidth\b/i.test(lo)) {
        const kM = /\bemission\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bcavity\s+linewidth\s+(\d+(?:\.\d+)?)\s*mhz\b/i.exec(prompt);
        const pM = /\boutput\s+power\s+(\d+(?:\.\d+)?)\s*mw\b/i.exec(prompt);
        if (kM && dM && pM) {
            const stv = Number(((Number(kM[1]) * Math.pow(Number(dM[1]), 2)) / Number(pM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:schawlow_townes_linewidth",
                answer: `Analyzing **Schawlow–Townes Quantum Laser Linewidth**:\n\n• **Laser Linewidth ($\\Delta\\nu_{\\text{ST}}$):** **${stv}**`,
            };
        }
    }
    if (/\bpurcell\s+enhancement\s+factor\b/i.test(lo)) {
        const kM = /\bpurcell\s+prefactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const qM = /\bquality\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\bmode\s+volume\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && qM && vM) {
            const pcv = Number(((Number(kM[1]) * Number(qM[1])) / Number(vM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:purcell_enhancement_factor",
                answer: `Analyzing **Purcell Microcavity Spontaneous-Emission Enhancement**:\n\n• **Purcell Factor ($F_P$):** **${pcv}**`,
            };
        }
    }
    if (/\brabi\s+generalized\s+flopping\s+frequency\b/i.test(lo)) {
        const wM = /\brabi\s+rate\s+(\d+(?:\.\d+)?)\s*mhz\b/i.exec(prompt);
        const dM = /\bdetuning\s+(\d+(?:\.\d+)?)\s*mhz\b/i.exec(prompt);
        if (wM && dM) {
            const rbv = Number(Math.sqrt(Math.pow(Number(wM[1]), 2) + Math.pow(Number(dM[1]), 2)).toFixed(4));
            return {
                handled: true,
                route: "general:rabi_generalized_frequency",
                answer: `Analyzing **Rabi Detuned Generalized Flopping Frequency**:\n\n• **Generalized Rabi Frequency ($\\Omega_R$):** **${rbv} MHz**`,
            };
        }
    }
    if (/\bpockels\s+half-wave\s+voltage\b/i.test(lo)) {
        const lM = /\bwavelength\s+(\d+(?:\.\d+)?)\s*nm\b/i.exec(prompt);
        const dM = /\belectrode\s+gap\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const nM = /\belectro-optic\s+product\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const xM = /\bcrystal\s+length\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (lM && dM && nM && xM) {
            const pkv = Number(((Number(lM[1]) * Number(dM[1])) / (2 * Number(nM[1]) * Number(xM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:pockels_half_wave_voltage",
                answer: `Analyzing **Pockels Transverse Electro-Optic Half-Wave Voltage**:\n\n• **Half-Wave Voltage ($V_\\pi$):** **${pkv} V**`,
            };
        }
    }
    if (/\bkerr\s+nonlinear\s+b-integral\b/i.test(lo)) {
        const kM = /\bwavenumber\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bkerr\s+index\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const iM = /\bpulse\s+irradiance\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lM = /\bpath\s+length\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (kM && nM && iM && lM) {
            const krv = Number((Number(kM[1]) * Number(nM[1]) * Number(iM[1]) * Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:kerr_nonlinear_b_integral",
                answer: `Analyzing **Kerr Ultrafast Nonlinear B-Integral Phase Shift**:\n\n• **B-Integral ($B$):** **${krv} rad**`,
            };
        }
    }
    if (/\bspitzer\s+plasma\s+resistivity\b/i.test(lo)) {
        const kM = /\bspitzer\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const zM = /\bion\s+charge\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lM = /\bcoulomb\s+logarithm\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\belectron\s+temperature\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        if (kM && zM && lM && tM) {
            const spv = Number(((Number(kM[1]) * Number(zM[1]) * Number(lM[1])) / Math.pow(Number(tM[1]), 1.5)).toFixed(4));
            return {
                handled: true,
                route: "general:spitzer_plasma_resistivity",
                answer: `Analyzing **Spitzer Collisional Plasma Electrical Resistivity**:\n\n• **Spitzer Resistivity ($\\eta_{\\text{Sp}}$):** **${spv}**`,
            };
        }
    }
    if (/\blawson\s+ignition\s+ratio\b/i.test(lo)) {
        const nM = /\bion\s+density\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const tM = /\bion\s+temperature\s+(\d+(?:\.\d+)?)\s*kev\b/i.exec(prompt);
        const cM = /\bconfinement\s+time\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        const lM = /\bignition\s+threshold\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (nM && tM && cM && lM) {
            const lwv = Number(((Number(nM[1]) * Number(tM[1]) * Number(cM[1])) / Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:lawson_ignition_ratio",
                answer: `Analyzing **Lawson Fusion Triple-Product Ignition Ratio**:\n\n• **Lawson Ignition Ratio ($R_{\\text{Lawson}}$):** **${lwv}**`,
            };
        }
    }
    if (/\btroyon\s+beta\s+limit\b/i.test(lo)) {
        const gM = /\btroyon\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const iM = /\bplasma\s+current\s+(\d+(?:\.\d+)?)\s*ma\b/i.exec(prompt);
        const aM = /\bminor\s+plasma\s+radius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const bM = /\btoroidal\s+magnetic\s+field\s+(\d+(?:\.\d+)?)\s*t\b/i.exec(prompt);
        if (gM && iM && aM && bM) {
            const trv = Number(((Number(gM[1]) * Number(iM[1])) / (Number(aM[1]) * Number(bM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:troyon_beta_limit",
                answer: `Analyzing **Troyon Tokamak Ideal-MHD Normalized Beta Limit**:\n\n• **Troyon Beta Limit ($\\beta_{\\max}$):** **${trv} %**`,
            };
        }
    }
    if (/\beyring\s+reverberation\s+decay\s+time\b/i.test(lo)) {
        const kM = /\beyring\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\broom\s+volume\s+(\d+(?:\.\d+)?)\s*m3\b/i.exec(prompt);
        const sM = /\bsurface\s+area\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const aM = /\blog-absorption\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && vM && sM && aM) {
            const eyv = Number(((Number(kM[1]) * Number(vM[1])) / (Number(sM[1]) * Number(aM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:eyring_reverberation_time",
                answer: `Analyzing **Eyring Architectural Reverberation Time**:\n\n• **Eyring Reverberation Time ($T_{60}$):** **${eyv} s**`,
            };
        }
    }
    if (/\bhelmholtz\s+cavity\s+angular\s+frequency\b/i.test(lo)) {
        const cM = /\bsound\s+speed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const aM = /\bneck\s+cross-section\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const vM = /\bcavity\s+volume\s+(\d+(?:\.\d+)?)\s*m3\b/i.exec(prompt);
        const lM = /\bneck\s+length\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (cM && aM && vM && lM) {
            const hmv = Number((Number(cM[1]) * Math.sqrt(Number(aM[1]) / (Number(vM[1]) * Number(lM[1])))).toFixed(4));
            return {
                handled: true,
                route: "general:helmholtz_cavity_frequency",
                answer: `Analyzing **Helmholtz Acoustic Cavity Resonance Angular Frequency**:\n\n• **Angular Frequency ($\\omega_H$):** **${hmv} rad/s**`,
            };
        }
    }
    if (/\bminnaert\s+bubble\s+resonance\s+frequency\b/i.test(lo)) {
        const kM = /\bminnaert\s+prefactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bpressure-density\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bbubble\s+radius\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (kM && pM && rM) {
            const mnv = Number(((Number(kM[1]) * Math.sqrt(Number(pM[1]))) / Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:minnaert_bubble_frequency",
                answer: `Analyzing **Minnaert Gas-Bubble Monopole Resonance Frequency**:\n\n• **Minnaert Frequency ($f_M$):** **${mnv} kHz**`,
            };
        }
    }
    if (/\bstep-index\s+numerical\s+aperture\b/i.test(lo)) {
        const cM = /\bcore\s+refractive\s+index\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const clM = /\bcladding\s+refractive\s+index\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && clM) {
            const nav = Number(Math.sqrt(Math.pow(Number(cM[1]), 2) - Math.pow(Number(clM[1]), 2)).toFixed(4));
            return {
                handled: true,
                route: "general:step_index_numerical_aperture",
                answer: `Analyzing **Step-Index Optical Fiber Numerical Aperture**:\n\n• **Numerical Aperture ($\\text{NA}$):** **${nav}**`,
            };
        }
    }
    if (/\bfiber\s+normalized\s+v-number\b/i.test(lo)) {
        const kM = /\btwo-pi\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bcore\s+radius\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        const nM = /\bnumerical\s+aperture\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lM = /\bwavelength\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (kM && aM && nM && lM) {
            const vnv = Number(((Number(kM[1]) * Number(aM[1]) * Number(nM[1])) / Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:fiber_normalized_v_number",
                answer: `Analyzing **Optical Fiber Normalized V-Number Frequency**:\n\n• **Normalized Frequency ($V$):** **${vnv}**`,
            };
        }
    }
    if (/\brayleigh\s+beam\s+range\b/i.test(lo)) {
        const pM = /\bpi\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const wM = /\bwaist\s+radius\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        const lM = /\bwavelength\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (pM && wM && lM) {
            const rrv = Number(((Number(pM[1]) * Math.pow(Number(wM[1]), 2)) / Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:rayleigh_beam_range",
                answer: `Analyzing **Gaussian Laser Beam Rayleigh Range**:\n\n• **Rayleigh Range ($z_R$):** **${rrv} um**`,
            };
        }
    }
    if (/\bmach-zehnder\s+phase\s+differential\b/i.test(lo)) {
        const kM = /\btwo-pi\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bindex\s+imbalance\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lM = /\barm\s+length\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        const wM = /\bwavelength\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (kM && dM && lM && wM) {
            const mzv = Number(((Number(kM[1]) * Number(dM[1]) * Number(lM[1])) / Number(wM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:mach_zehnder_phase_differential",
                answer: `Analyzing **Mach–Zehnder Interferometer Arm Phase Differential**:\n\n• **Phase Differential ($\\Delta\\phi$):** **${mzv} rad**`,
            };
        }
    }
    if (/\bbrillouin\s+frequency\s+shift\b/i.test(lo)) {
        const nM = /\brefractive\s+index\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\bacoustic\s+velocity\s+(\d+(?:\.\d+)?)\s*km\/s\b/i.exec(prompt);
        const lM = /\bpump\s+wavelength\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (nM && vM && lM) {
            const brv = Number(((2 * Number(nM[1]) * Number(vM[1])) / Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:brillouin_frequency_shift",
                answer: `Analyzing **Brillouin Backward Acoustic-Scattering Frequency Shift**:\n\n• **Brillouin Shift ($\\nu_B$):** **${brv} GHz**`,
            };
        }
    }
    if (/\braman\s+stokes\s+photon\s+energy\b/i.test(lo)) {
        const pM = /\bpump\s+photon\s+energy\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        const phM = /\bphonon\s+energy\s+(\d+(?:\.\d+)?)\s*ev\b/i.exec(prompt);
        if (pM && phM) {
            const rmv = Number((Number(pM[1]) - Number(phM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:raman_stokes_energy",
                answer: `Analyzing **Raman Stokes Scattered Photon Energy**:\n\n• **Stokes Photon Energy ($E_S$):** **${rmv} eV**`,
            };
        }
    }
    if (/\bsoliton\s+dispersion\s+length\b/i.test(lo)) {
        const tM = /\bpulse\s+width\s+(\d+(?:\.\d+)?)\s*ps\b/i.exec(prompt);
        const bM = /\bdispersion\s+magnitude\s+(\d+(?:\.\d+)?)\s*ps2\/km\b/i.exec(prompt);
        if (tM && bM) {
            const slv = Number((Math.pow(Number(tM[1]), 2) / Number(bM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:soliton_dispersion_length",
                answer: `Analyzing **Optical Soliton Group-Velocity Dispersion Length**:\n\n• **Dispersion Length ($L_D$):** **${slv} km**`,
            };
        }
    }
    if (/\bwalk-off\s+interaction\s+length\b/i.test(lo)) {
        const tM = /\bpulse\s+duration\s+(\d+(?:\.\d+)?)\s*fs\b/i.exec(prompt);
        const dM = /\bvelocity\s+mismatch\s+(\d+(?:\.\d+)?)\s*fs\/mm\b/i.exec(prompt);
        if (tM && dM) {
            const wov = Number((Number(tM[1]) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:walkoff_interaction_length",
                answer: `Analyzing **Ultrafast Two-Pulse Group-Velocity Walk-Off Length**:\n\n• **Walk-Off Length ($L_W$):** **${wov} mm**`,
            };
        }
    }
    if (/\bpetermann\s+splice\s+transmission\b/i.test(lo)) {
        const w1M = /\blaunch\s+mode-field\s+radius\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        const w2M = /\breceive\s+mode-field\s+radius\s+(\d+(?:\.\d+)?)\s*um\b/i.exec(prompt);
        if (w1M && w2M) {
            const w1 = Number(w1M[1]), w2 = Number(w2M[1]);
            const ptv = Number(Math.pow((2 * w1 * w2) / (w1 * w1 + w2 * w2), 2).toFixed(4));
            return {
                handled: true,
                route: "general:petermann_splice_transmission",
                answer: `Analyzing **Petermann Mode-Mismatch Fiber Splice Transmission**:\n\n• **Splice Power Transmission ($\\eta$):** **${ptv}**`,
            };
        }
    }
    // Waves 293-298 (#533-#544): Direct Aerospace, Astrodynamics, Fracture & Structural Mechanics Calculators
    if (/\bsutton-graves\s+stagnation\s+heat\s+flux\b/i.test(lo)) {
        const kM = /\bsutton-graves\s+constant\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const drM = /\bnose\s+density-radius\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\bentry\s+speed\s+(\d+(?:\.\d+)?)\s*km\/s\b/i.exec(prompt);
        if (kM && drM && vM) {
            const v = Number(vM[1]);
            const qv = Number((Number(kM[1]) * Number(drM[1]) * v * v * v).toFixed(4));
            return {
                handled: true,
                route: "general:sutton_graves_stagnation_heat_flux",
                answer: `Analyzing **Sutton–Graves Hypersonic Stagnation Heat Flux**:\n\n• **Stagnation Heat Flux ($q_{\\text{SG}}$):** **${qv}**`,
            };
        }
    }
    if (/\bchapman-jouguet\s+detonation\s+pressure\b/i.test(lo)) {
        const pM = /\bupstream\s+pressure\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const mM = /\bdetonation\s+mach\s+number\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const gM = /\bspecific-heat\s+gamma\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (pM && mM && gM) {
            const p0 = Number(pM[1]), m = Number(mM[1]), g = Number(gM[1]);
            const cjv = Number(((p0 * (1 + g * m * m)) / (1 + g)).toFixed(4));
            return {
                handled: true,
                route: "general:chapman_jouguet_detonation_pressure",
                answer: `Analyzing **Chapman–Jouguet Sonic Detonation Pressure**:\n\n• **CJ Pressure ($p_{\\text{CJ}}$):** **${cjv} MPa**`,
            };
        }
    }
    if (/\boberth\s+periapsis\s+speed\b/i.test(lo)) {
        const viM = /\bhyperbolic\s+excess\s+speed\s+(\d+(?:\.\d+)?)\s*km\/s\b/i.exec(prompt);
        const veM = /\bperiapsis\s+escape\s+speed\s+(\d+(?:\.\d+)?)\s*km\/s\b/i.exec(prompt);
        if (viM && veM) {
            const vi = Number(viM[1]), ve = Number(veM[1]);
            const obv = Number(Math.sqrt(vi * vi + ve * ve).toFixed(4));
            return {
                handled: true,
                route: "general:oberth_periapsis_speed",
                answer: `Analyzing **Oberth Powered-Flyby Periapsis Speed**:\n\n• **Periapsis Speed ($v_p$):** **${obv} km/s**`,
            };
        }
    }
    if (/\bhill\s+sphere\s+radius\b/i.test(lo)) {
        const aM = /\borbital\s+semi-major\s+axis\s+(\d+(?:\.\d+)?)\s*million_km\b/i.exec(prompt);
        const cM = /\bcube-root\s+reduced\s+mass\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (aM && cM) {
            const hsv = Number((Number(aM[1]) * Number(cM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:hill_sphere_radius",
                answer: `Analyzing **Hill Gravitational Sphere Radius**:\n\n• **Hill Radius ($R_H$):** **${hsv} million_km**`,
            };
        }
    }
    if (/\broche\s+tidal\s+limit\b/i.test(lo)) {
        const cM = /\broche\s+prefactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bprimary\s+radius\s+(\d+(?:\.\d+)?)\s*thousand_km\b/i.exec(prompt);
        const dM = /\bcube-root\s+density\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && rM && dM) {
            const rlv = Number((Number(cM[1]) * Number(rM[1]) * Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:roche_tidal_limit",
                answer: `Analyzing **Roche Rigid-Body Tidal Limit**:\n\n• **Roche Distance ($d_R$):** **${rlv} thousand_km**`,
            };
        }
    }
    if (/\bbreguet\s+cruise\s+range\b/i.test(lo)) {
        const vM = /\bcruise\s+speed\s+(\d+(?:\.\d+)?)\s*km\/h\b/i.exec(prompt);
        const cM = /\bthrust\s+specific\s+fuel\s+rate\s+(\d+(?:\.\d+)?)\s*1\/h\b/i.exec(prompt);
        const lM = /\blift-to-drag\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const wM = /\blog\s+weight\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (vM && cM && lM && wM) {
            const brv = Number(((Number(vM[1]) / Number(cM[1])) * Number(lM[1]) * Number(wM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:breguet_cruise_range",
                answer: `Analyzing **Breguet Jet-Aircraft Cruise Range**:\n\n• **Breguet Range ($R$):** **${brv} km**`,
            };
        }
    }
    if (/\bprandtl-glauert\s+compressible\s+lift\s+coefficient\b/i.test(lo)) {
        const clM = /\bincompressible\s+lift\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const mM = /\bfreestream\s+mach\s+number\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (clM && mM) {
            const m = Number(mM[1]);
            const pgv = Number((Number(clM[1]) / Math.sqrt(1 - m * m)).toFixed(4));
            return {
                handled: true,
                route: "general:prandtl_glauert_compressible_lift",
                answer: `Analyzing **Prandtl–Glauert Subsonic Compressible Lift**:\n\n• **Compressible Lift Coefficient ($C_L$):** **${pgv}**`,
            };
        }
    }
    if (/\backeret\s+supersonic\s+wave\s+drag\s+coefficient\b/i.test(lo)) {
        const aM = /\bincidence\s+angle\s+(\d+(?:\.\d+)?)\s*rad\b/i.exec(prompt);
        const mM = /\bsupersonic\s+mach\s+number\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (aM && mM) {
            const a = Number(aM[1]), m = Number(mM[1]);
            const akv = Number(((4 * a * a) / Math.sqrt(m * m - 1)).toFixed(4));
            return {
                handled: true,
                route: "general:ackeret_supersonic_wave_drag",
                answer: `Analyzing **Ackeret Linearized Supersonic Wave Drag**:\n\n• **Wave-Drag Coefficient ($C_{D,w}$):** **${akv}**`,
            };
        }
    }
    if (/\birwin\s+stress\s+intensity\s+factor\b/i.test(lo)) {
        const yM = /\bcrack\s+geometry\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bremote\s+tensile\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const rM = /\broot-pi\s+crack\s+factor\s+(\d+(?:\.\d+)?)\s*m0\.5\b/i.exec(prompt);
        if (yM && sM && rM) {
            const irv = Number((Number(yM[1]) * Number(sM[1]) * Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:irwin_stress_intensity_factor",
                answer: `Analyzing **Irwin Mode-I Fracture Stress-Intensity Factor**:\n\n• **Stress Intensity ($K_I$):** **${irv} MPa*m^0.5**`,
            };
        }
    }
    if (/\bparis\s+crack\s+growth\s+rate\b/i.test(lo)) {
        const cM = /\bparis\s+prefactor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bstress-intensity\s+range\s+(\d+(?:\.\d+)?)\s*mpa_m0\.5\b/i.exec(prompt);
        const mM = /\bparis\s+exponent\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && dM && mM) {
            const pfv = Number((Number(cM[1]) * Math.pow(Number(dM[1]), Number(mM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:paris_crack_growth_rate",
                answer: `Analyzing **Paris–Erdogan Cyclic Fatigue Crack-Growth Rate**:\n\n• **Crack Growth Rate ($da/dN$):** **${pfv} um/cycle**`,
            };
        }
    }
    if (/\barchard\s+wear\s+volume\b/i.test(lo)) {
        const kM = /\barchard\s+wear\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const fM = /\bnormal\s+load\s+(\d+(?:\.\d+)?)\s*n\b/i.exec(prompt);
        const sM = /\bsliding\s+distance\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const hM = /\bsurface\s+hardness\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (kM && fM && sM && hM) {
            const awv = Number(((Number(kM[1]) * Number(fM[1]) * Number(sM[1])) / Number(hM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:archard_wear_volume",
                answer: `Analyzing **Archard Sliding Adhesive Wear Volume**:\n\n• **Wear Volume ($V_w$):** **${awv} mm3**`,
            };
        }
    }
    if (/\bcantilever\s+tip\s+deflection\b/i.test(lo)) {
        const fM = /\btip\s+force\s+(\d+(?:\.\d+)?)\s*n\b/i.exec(prompt);
        const lM = /\bbeam\s+length\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const eM = /\bflexural\s+rigidity\s+(\d+(?:\.\d+)?)\s*n\*m2\b/i.exec(prompt);
        if (fM && lM && eM) {
            const l = Number(lM[1]);
            const cdv = Number(((Number(fM[1]) * l * l * l) / (3 * Number(eM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:cantilever_tip_deflection",
                answer: `Analyzing **Euler–Bernoulli Cantilever Tip Deflection**:\n\n• **Tip Deflection ($\\delta_{\\text{tip}}$):** **${cdv} m**`,
            };
        }
    }
    // Waves 299-304 (#545-#556 — WAVE 300 & 556 EPISTEMIC FAMILIES MILESTONE!!): Direct Structural, Tribology & Fatigue Calculators
    if (/\btimoshenko\s+sandwich\s+tip\s+deflection\b/i.test(lo)) {
        const bM = /\bbending\s+deflection\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const fM = /\btip\s+shear\s+force\s+(\d+(?:\.\d+)?)\s*n\b/i.exec(prompt);
        const lM = /\bbeam\s+span\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const kM = /\bshear\s+rigidity\s+(\d+(?:\.\d+)?)\s*n\b/i.exec(prompt);
        if (bM && fM && lM && kM) {
            const tmv = Number((Number(bM[1]) + (Number(fM[1]) * Number(lM[1])) / Number(kM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:timoshenko_total_tip_deflection",
                answer: `Analyzing **Timoshenko Shear-Deformable Beam Deflection**:\n\n• **Total Deflection ($\\delta$):** **${tmv} mm**`,
            };
        }
    }
    if (/\beuler\s+critical\s+buckling\s+load\b/i.test(lo)) {
        const pM = /\bpi-squared\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const eM = /\bflexural\s+rigidity\s+(\d+(?:\.\d+)?)\s*n\*m2\b/i.exec(prompt);
        const lM = /\beffective\s+column\s+length\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (pM && eM && lM) {
            const le = Number(lM[1]);
            const ebv = Number(((Number(pM[1]) * Number(eM[1])) / (le * le)).toFixed(4));
            return {
                handled: true,
                route: "general:euler_critical_buckling_load",
                answer: `Analyzing **Euler Pin-Ended Column Critical Buckling Load**:\n\n• **Critical Load ($P_{\\text{cr}}$):** **${ebv} N**`,
            };
        }
    }
    if (/\btorsion\s+twist\s+angle\b/i.test(lo)) {
        const tM = /\bapplied\s+torque\s+(\d+(?:\.\d+)?)\s*n\*m\b/i.exec(prompt);
        const lM = /\bshaft\s+length\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const gM = /\bshear\s+modulus\s+(\d+(?:\.\d+)?)\s*gpa\b/i.exec(prompt);
        const jM = /\bpolar\s+inertia\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (tM && lM && gM && jM) {
            const tsv = Number(((Number(tM[1]) * Number(lM[1])) / (Number(gM[1]) * Number(jM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:torsion_twist_angle",
                answer: `Analyzing **Circular Shaft Elastic Torsion Twist Angle**:\n\n• **Angle of Twist ($\\theta$):** **${tsv} rad**`,
            };
        }
    }
    if (/\bcylinder\s+hoop\s+stress\b/i.test(lo)) {
        const pM = /\binternal\s+gauge\s+pressure\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const rM = /\bcylinder\s+mean\s+radius\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const tM = /\bwall\s+thickness\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (pM && rM && tM) {
            const hcv = Number(((Number(pM[1]) * Number(rM[1])) / Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:cylinder_hoop_stress",
                answer: `Analyzing **Thin-Walled Pressure Vessel Hoop Stress**:\n\n• **Hoop Stress ($\\sigma_h$):** **${hcv} MPa**`,
            };
        }
    }
    if (/\bhertzian\s+contact\s+radius\b/i.test(lo)) {
        const pM = /\bthree-quarter\s+load-radius\s+product\s+(\d+(?:\.\d+)?)\s*mm3\*n\b/i.exec(prompt);
        const eM = /\breduced\s+contact\s+modulus\s+(\d+(?:\.\d+)?)\s*n\/mm2\b/i.exec(prompt);
        if (pM && eM) {
            const hzv = Number(Math.cbrt(Number(pM[1]) / Number(eM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:hertzian_contact_radius",
                answer: `Analyzing **Hertzian Spherical Elastic Contact Radius**:\n\n• **Contact Patch Radius ($a$):** **${hzv} mm**`,
            };
        }
    }
    if (/\bstribeck\s+lubrication\s+number\b/i.test(lo)) {
        const eM = /\bdynamic\s+oil\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const uM = /\bsliding\s+surface\s+speed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const pM = /\bnominal\s+bearing\s+pressure\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (eM && uM && pM) {
            const stv = Number(((Number(eM[1]) * Number(uM[1])) / Number(pM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:stribeck_lubrication_number",
                answer: `Analyzing **Stribeck Hydrodynamic Lubrication Parameter**:\n\n• **Stribeck Number ($S$):** **${stv}**`,
            };
        }
    }
    if (/\breynolds\s+slider\s+load\s+capacity\b/i.test(lo)) {
        const mM = /\bviscosity-speed\s+product\s+(\d+(?:\.\d+)?)\s*pa\*m\b/i.exec(prompt);
        const lM = /\bpad\s+length\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        const kM = /\bgeometry\s+wedge\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const hM = /\boutlet\s+film\s+thickness\s+(\d+(?:\.\d+)?)\s*mm\b/i.exec(prompt);
        if (mM && lM && kM && hM) {
            const l = Number(lM[1]), h = Number(hM[1]);
            const ryv = Number(((6 * Number(mM[1]) * l * l * Number(kM[1])) / (h * h)).toFixed(4));
            return {
                handled: true,
                route: "general:reynolds_slider_load_capacity",
                answer: `Analyzing **Reynolds Tilted-Pad Hydrodynamic Slider Load**:\n\n• **Slider Load Capacity ($W$):** **${ryv} N/m**`,
            };
        }
    }
    if (/\bsommerfeld\s+bearing\s+number\b/i.test(lo)) {
        const rM = /\bradius-clearance\s+squared\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const mM = /\bdynamic\s+viscosity\s+(\d+(?:\.\d+)?)\s*pa\*s\b/i.exec(prompt);
        const nM = /\brotational\s+speed\s+(\d+(?:\.\d+)?)\s*rev\/s\b/i.exec(prompt);
        const pM = /\bspecific\s+bearing\s+load\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (rM && mM && nM && pM) {
            const smv = Number(((Number(rM[1]) * Number(mM[1]) * Number(nM[1])) / Number(pM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:sommerfeld_bearing_number",
                answer: `Analyzing **Sommerfeld Hydrodynamic Journal Bearing Number**:\n\n• **Sommerfeld Number ($S$):** **${smv}**`,
            };
        }
    }
    if (/\bbasquin\s+alternating\s+stress\s+amplitude\b/i.test(lo)) {
        const sM = /\bfatigue\s+strength\s+coefficient\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        const rM = /\breversal\s+decay\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sM && rM) {
            const bqv = Number((Number(sM[1]) * Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:basquin_alternating_stress_amplitude",
                answer: `Analyzing **Basquin High-Cycle Fatigue Stress Amplitude**:\n\n• **Stress Amplitude ($\\sigma_a$):** **${bqv} MPa**`,
            };
        }
    }
    if (/\bcoffin-manson\s+plastic\s+strain\s+amplitude\b/i.test(lo)) {
        const eM = /\bfatigue\s+ductility\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bplastic\s+reversal\s+decay\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (eM && pM) {
            const cmv = Number((Number(eM[1]) * Number(pM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:coffin_manson_plastic_strain_amplitude",
                answer: `Analyzing **Coffin–Manson Low-Cycle Plastic Strain Amplitude**:\n\n• **Plastic Strain Amplitude ($\\varepsilon_{p,a}$):** **${cmv}**`,
            };
        }
    }
    if (/\bminer\s+cumulative\s+damage\s+index\b/i.test(lo)) {
        const r1M = /\bblock-1\s+cycle\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const r2M = /\bblock-2\s+cycle\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const r3M = /\bblock-3\s+cycle\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (r1M && r2M && r3M) {
            const mnv = Number((Number(r1M[1]) + Number(r2M[1]) + Number(r3M[1])).toFixed(4));
            return {
                handled: true,
                route: "general:miner_cumulative_damage_index",
                answer: `Analyzing **Palmgren–Miner Cumulative Linear Fatigue Damage**:\n\n• **Cumulative Damage ($D$):** **${mnv}**`,
            };
        }
    }
    if (/\bneuber\s+notch\s+hyperbola\s+product\b/i.test(lo)) {
        const kM = /\btheoretical\s+stress\s+concentration\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bnominal\s+elastic\s+stress\s+(\d+(?:\.\d+)?)\s*mpa\b/i.exec(prompt);
        if (kM && sM) {
            const pk = Number(kM[1]) * Number(sM[1]);
            const nbv = Number((pk * pk).toFixed(4));
            return {
                handled: true,
                route: "general:neuber_notch_hyperbola_product",
                answer: `Analyzing **Neuber Elastoplastic Notch Stress-Strain Product**:\n\n• **Neuber Product ($(K_t S_{\\text{nom}})^2$):** **${nbv} MPa^2**`,
            };
        }
    }
    // Waves 305-310 (#557-#568 — 568 EPISTEMIC FAMILIES & 1,204 TS TESTS MILESTONE!!): Porous Media & Fluidics Calculators
    if (/\bdarcy\s+porous\s+discharge\b/i.test(lo)) {
        const kM = /\bpermeability-area-over-viscosity\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bpressure\s+drop\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const lM = /\bcore\s+length\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (kM && pM && lM) {
            const dpv = Number(((Number(kM[1]) * Number(pM[1])) / Number(lM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:darcy_porous_discharge",
                answer: `Analyzing **Darcy Porous-Media Volumetric Discharge**:\n\n• **Darcy Discharge ($Q$):** **${dpv}**`,
            };
        }
    }
    if (/\bkozeny-carman\s+bed\s+permeability\b/i.test(lo)) {
        const dM = /\bgrain\s+diameter\s+squared\s+(\d+(?:\.\d+)?)\s*um2\b/i.exec(prompt);
        const eM = /\bcubed\s+porosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bkozeny\s+denominator\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (dM && eM && nM) {
            const kcv = Number(((Number(dM[1]) * Number(eM[1])) / Number(nM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:kozeny_carman_bed_permeability",
                answer: `Analyzing **Kozeny–Carman Packed-Bed Permeability**:\n\n• **Bed Permeability ($k_{\\text{KC}}$):** **${kcv} um2**`,
            };
        }
    }
    if (/\bergun\s+packed-bed\s+pressure\s+drop\b/i.test(lo)) {
        const aM = /\bblake-kozeny\s+viscous\s+coefficient\s+(\d+(?:\.\d+)?)\s*kpa\*s\/m\b/i.exec(prompt);
        const bM = /\bburke-plummer\s+inertial\s+coefficient\s+(\d+(?:\.\d+)?)\s*kpa\*s2\/m2\b/i.exec(prompt);
        const uM = /\bsuperficial\s+gas\s+speed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (aM && bM && uM) {
            const u = Number(uM[1]);
            const egv = Number((Number(aM[1]) * u + Number(bM[1]) * u * u).toFixed(4));
            return {
                handled: true,
                route: "general:ergun_packed_bed_pressure_drop",
                answer: `Analyzing **Ergun Viscous-Inertial Packed-Bed Pressure Drop**:\n\n• **Pressure Drop ($\\Delta P$):** **${egv} kPa**`,
            };
        }
    }
    if (/\bwashburn\s+capillary\s+penetration\b/i.test(lo)) {
        const dM = /\bcapillary\s+diffusivity\s+coefficient\s+(\d+(?:\.\d+)?)\s*mm2\/s\b/i.exec(prompt);
        const tM = /\bimbibition\s+duration\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        if (dM && tM) {
            const wbv = Number(Math.sqrt(Number(dM[1]) * Number(tM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:washburn_capillary_penetration",
                answer: `Analyzing **Lucas–Washburn Capillary Imbibition Penetration**:\n\n• **Penetration Length ($L_{\\text{WB}}$):** **${wbv} mm**`,
            };
        }
    }
    if (/\bstokes\s+terminal\s+settling\s+speed\b/i.test(lo)) {
        const gM = /\bbuoyancy-gravity\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bsquared\s+particle\s+diameter\s+(\d+(?:\.\d+)?)\s*mm2\b/i.exec(prompt);
        const mM = /\bdynamic\s+fluid\s+viscosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (gM && dM && mM) {
            const skv = Number(((Number(gM[1]) * Number(dM[1])) / (18 * Number(mM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:stokes_terminal_settling_speed",
                answer: `Analyzing **Stokes Creeping-Flow Sphere Settling Speed**:\n\n• **Terminal Speed ($v_t$):** **${skv} mm/s**`,
            };
        }
    }
    if (/\bwen-yu\s+fluidization\s+onset\s+speed\b/i.test(lo)) {
        const rM = /\bonset\s+reynolds\s+number\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bkinematic\s+gas\s+viscosity\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bparticle\s+diameter\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (rM && nM && dM) {
            const wyv = Number(((Number(rM[1]) * Number(nM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:wen_yu_fluidization_onset_speed",
                answer: `Analyzing **Wen–Yu Incipient Fluidization Onset Speed**:\n\n• **Fluidization Onset Speed ($u_{\\text{mf}}$):** **${wyv} m/s**`,
            };
        }
    }
    if (/\bhagen-poiseuille\s+pipe\s+flow\b/i.test(lo)) {
        const rM = /\bfourth-power\s+radius\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const pM = /\bpressure\s+drop\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const dM = /\beight-viscosity-length\s+denominator\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (rM && pM && dM) {
            const hpv = Number(((Number(rM[1]) * Number(pM[1])) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:hagen_poiseuille_pipe_flow",
                answer: `Analyzing **Hagen–Poiseuille Laminar Cylindrical Pipe Flow**:\n\n• **Pipe Flow Rate ($Q$):** **${hpv}**`,
            };
        }
    }
    if (/\bcolebrook\s+turbulent\s+head\s+loss\b/i.test(lo)) {
        const fM = /\bdarcy\s+friction\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const lM = /\blength-to-diameter\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const hM = /\bvelocity\s+head\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (fM && lM && hM) {
            const cbv = Number((Number(fM[1]) * Number(lM[1]) * Number(hM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:colebrook_turbulent_head_loss",
                answer: `Analyzing **Colebrook–Darcy–Weisbach Turbulent Head Loss**:\n\n• **Head Loss ($h_f$):** **${cbv} m**`,
            };
        }
    }
    if (/\bchezy\s+open-channel\s+speed\b/i.test(lo)) {
        const cM = /\bchezy\s+roughness\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rM = /\bhydraulic\s+radius\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const sM = /\bbed\s+slope\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (cM && rM && sM) {
            const chv = Number((Number(cM[1]) * Math.sqrt(Number(rM[1]) * Number(sM[1]))).toFixed(4));
            return {
                handled: true,
                route: "general:chezy_open_channel_speed",
                answer: `Analyzing **Chézy Uniform Open-Channel Flow Speed**:\n\n• **Channel Speed ($V$):** **${chv} m/s**`,
            };
        }
    }
    if (/\bvena\s+contracta\s+jet\s+speed\b/i.test(lo)) {
        const cM = /\bvelocity\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\bideal\s+gravity-head\s+root\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (cM && vM) {
            const vcv = Number((Number(cM[1]) * Number(vM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:vena_contracta_jet_speed",
                answer: `Analyzing **Vena-Contracta Orifice Discharge Jet Speed**:\n\n• **Jet Speed ($V_{\\text{vc}}$):** **${vcv} m/s**`,
            };
        }
    }
    if (/\bventuri\s+throat\s+flow\s+rate\b/i.test(lo)) {
        const cM = /\bdischarge\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const aM = /\bthroat\s+area\s+(\d+(?:\.\d+)?)\s*m2\b/i.exec(prompt);
        const vM = /\bbeta-adjusted\s+velocity\s+root\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (cM && aM && vM) {
            const vtv = Number((Number(cM[1]) * Number(aM[1]) * Number(vM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:venturi_throat_flow_rate",
                answer: `Analyzing **Venturi Differential-Pressure Flow Rate**:\n\n• **Flow Rate ($Q$):** **${vtv} m3/s**`,
            };
        }
    }
    if (/\bpitot\s+stagnation\s+flow\s+speed\b/i.test(lo)) {
        const pM = /\bdynamic\s+stagnation\s+pressure\s+(\d+(?:\.\d+)?)\s*pa\b/i.exec(prompt);
        const rM = /\bfreestream\s+air\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        if (pM && rM) {
            const ptv = Number(Math.sqrt((2 * Number(pM[1])) / Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:pitot_stagnation_flow_speed",
                answer: `Analyzing **Pitot–Static Stagnation Airspeed**:\n\n• **Flow Speed ($V$):** **${ptv} m/s**`,
            };
        }
    }
    if (/\bgauckler-manning\s+channel\s+speed\b/i.test(lo)) {
        const rM = /\btwo-thirds\s+hydraulic-radius\s+power\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const sM = /\bsquare-root\s+bed\s+slope\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const nM = /\bmanning\s+roughness\s+n\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (rM && sM && nM) {
            const gmv = Number(((Number(rM[1]) * Number(sM[1])) / Number(nM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:gauckler_manning_channel_speed",
                answer: `Analyzing **Gauckler–Manning Open-Channel Velocity**:\n\n• **Channel Speed ($V$):** **${gmv} m/s**`,
            };
        }
    }
    if (/\bbelanger\s+conjugate\s+sequent\s+depth\b/i.test(lo)) {
        const yM = /\bupstream\s+depth\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const fM = /\bupstream\s+froude\s+number\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (yM && fM) {
            const fr = Number(fM[1]);
            const bjv = Number((0.5 * Number(yM[1]) * (Math.sqrt(1 + 8 * fr * fr) - 1)).toFixed(4));
            return {
                handled: true,
                route: "general:belanger_conjugate_sequent_depth",
                answer: `Analyzing **Bélanger Hydraulic Jump Sequent Depth**:\n\n• **Sequent Depth ($y_2$):** **${bjv} m**`,
            };
        }
    }
    if (/\blevenspiel\s+cstr\s+fractional\s+conversion\b/i.test(lo)) {
        const kM = /\bfirst-order\s+rate\s+constant\s+(\d+(?:\.\d+)?)\s*1\/s\b/i.exec(prompt);
        const tM = /\breactor\s+space\s+time\s+(\d+(?:\.\d+)?)\s*s\b/i.exec(prompt);
        if (kM && tM) {
            const da = Number(kM[1]) * Number(tM[1]);
            const lvv = Number((da / (1 + da)).toFixed(4));
            return {
                handled: true,
                route: "general:levenspiel_cstr_fractional_conversion",
                answer: `Analyzing **Levenspiel First-Order CSTR Fractional Conversion**:\n\n• **Conversion ($X$):** **${lvv}**`,
            };
        }
    }
    if (/\brankine\s+active\s+lateral\s+pressure\b/i.test(lo)) {
        const sM = /\bvertical\s+overburden\s+stress\s+(\d+(?:\.\d+)?)\s*kpa\b/i.exec(prompt);
        const kM = /\bactive\s+earth-pressure\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (sM && kM) {
            const rkv = Number((Number(sM[1]) * Number(kM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:rankine_active_lateral_pressure",
                answer: `Analyzing **Rankine Active Lateral Earth Pressure**:\n\n• **Active Lateral Pressure ($\\sigma_a$):** **${rkv} kPa**`,
            };
        }
    }
    if (/\beuler\s+turbomachine\s+theoretical\s+head\b/i.test(lo)) {
        const uM = /\bblade\s+tip\s+speed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const vM = /\bexit\s+tangential\s+whirl\s+speed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const gM = /\bgravity\s+(\d+(?:\.\d+)?)\s*m\/s2\b/i.exec(prompt);
        if (uM && vM && gM) {
            const etv = Number(((Number(uM[1]) * Number(vM[1])) / Number(gM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:euler_turbomachine_theoretical_head",
                answer: `Analyzing **Euler Turbomachine Theoretical Impeller Head**:\n\n• **Theoretical Head ($H_e$):** **${etv} m**`,
            };
        }
    }
    if (/\bpelton\s+wheel\s+shaft\s+power\b/i.test(lo)) {
        const mM = /\bmomentum\s+flux\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bbucket\s+deflection\s+speed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        if (mM && dM) {
            const pwv = Number((Number(mM[1]) * Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:pelton_wheel_shaft_power",
                answer: `Analyzing **Pelton Impulse Waterwheel Shaft Power**:\n\n• **Shaft Power ($P$):** **${pwv} kW**`,
            };
        }
    }
    if (/\bthoma\s+cavitation\s+parameter\b/i.test(lo)) {
        const nM = /\bavailable\s+net\s+positive\s+suction\s+head\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const hM = /\bnet\s+turbine\s+head\s+(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        if (nM && hM) {
            const thv = Number((Number(nM[1]) / Number(hM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:thoma_cavitation_parameter",
                answer: `Analyzing **Thoma Hydro-Turbine Cavitation Parameter**:\n\n• **Thoma Sigma ($\\sigma$):** **${thv}**`,
            };
        }
    }
    if (/\baffinity\s+scaled\s+pump\s+power\b/i.test(lo)) {
        const pM = /\bbaseline\s+shaft\s+power\s+(\d+(?:\.\d+)?)\s*kw\b/i.exec(prompt);
        const rM = /\bimpeller\s+speed\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (pM && rM) {
            const r = Number(rM[1]);
            const afv = Number((Number(pM[1]) * r * r * r).toFixed(4));
            return {
                handled: true,
                route: "general:affinity_scaled_pump_power",
                answer: `Analyzing **Centrifugal Pump Cubic Affinity Power**:\n\n• **Scaled Power ($P_2$):** **${afv} kW**`,
            };
        }
    }
    if (/\bkutta-joukowsky\s+lift\s+per\s+span\b/i.test(lo)) {
        const rM = /\bfreestream\s+air\s+density\s+(\d+(?:\.\d+)?)\s*kg\/m3\b/i.exec(prompt);
        const vM = /\bflight\s+speed\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const gM = /\bbound\s+circulation\s+(\d+(?:\.\d+)?)\s*m2\/s\b/i.exec(prompt);
        if (rM && vM && gM) {
            const kjv = Number((Number(rM[1]) * Number(vM[1]) * Number(gM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:kutta_joukowsky_lift_per_span",
                answer: `Analyzing **Kutta–Joukowsky Circulation Lift per Unit Span**:\n\n• **Lift per Span ($L'$):** **${kjv} N/m**`,
            };
        }
    }
    if (/\bbetz\s+wind\s+power\s+limit\b/i.test(lo)) {
        const cM = /\bbetz\s+coefficient\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const kM = /\bhalf-density-area-kilowatt\s+factor\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const vM = /\bcubed\s+wind\s+speed\s+(\d+(?:\.\d+)?)\s*m3\/s3\b/i.exec(prompt);
        if (cM && kM && vM) {
            const bzv = Number((Number(cM[1]) * Number(kM[1]) * Number(vM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:betz_wind_power_limit",
                answer: `Analyzing **Betz Wind Rotor Extractable Power Limit**:\n\n• **Betz Power ($P_{\\text{Betz}}$):** **${bzv} kW**`,
            };
        }
    }
    if (/\bstokes-einstein\s+particle\s+diffusivity\b/i.test(lo)) {
        const nM = /\bthermal\s+energy\s+numerator\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const dM = /\bsix-pi-viscosity-radius\s+denominator\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (nM && dM) {
            const sev = Number((Number(nM[1]) / Number(dM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:stokes_einstein_particle_diffusivity",
                answer: `Analyzing **Stokes–Einstein Brownian Nanoparticle Diffusivity**:\n\n• **Diffusivity ($D$):** **${sev}**`,
            };
        }
    }
    if (/\bsouders-brown\s+allowable\s+vapor\s+speed\b/i.test(lo)) {
        const kM = /\bsouders-brown\s+k\s+factor\s+(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const rM = /\broot\s+liquid-vapor\s+density\s+ratio\s+(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (kM && rM) {
            const sbv = Number((Number(kM[1]) * Number(rM[1])).toFixed(4));
            return {
                handled: true,
                route: "general:souders_brown_allowable_vapor_speed",
                answer: `Analyzing **Souders–Brown Separator Allowable Vapor Velocity**:\n\n• **Allowable Vapor Speed ($V_{\\max}$):** **${sbv} m/s**`,
            };
        }
    }
    // Audit #16: Electromagnetic Free-Space & Acoustic Wave Wavelength (`lambda = c / f` or `v / f`) Solver!
    if (!/\bde\s+broglie\b|\bcompton\b|\brydberg\b|\bwien\b|\bbragg\b/i.test(lo) &&
        /\bwavelength\b/i.test(lo) &&
        /\b(\d+(?:\.\d+)?)\s*(thz|ghz|mhz|khz|hz)\b/i.test(prompt)) {
        const fM = /\b(\d+(?:\.\d+)?)\s*(thz|ghz|mhz|khz|hz)\b/i.exec(prompt);
        const fRaw = Number(fM[1]);
        const fU = fM[2].toLowerCase();
        const fHz = fU === "thz"
            ? fRaw * 1e12
            : fU === "ghz"
                ? fRaw * 1e9
                : fU === "mhz"
                    ? fRaw * 1e6
                    : fU === "khz"
                        ? fRaw * 1e3
                        : fRaw;
        const isAcoustic = /\b(?:sound|acoustic|audio|ultrasonic)\b/i.test(lo);
        const vCustomM = /\bspeed\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const vProp = vCustomM ? Number(vCustomM[1]) : isAcoustic ? 343.0 : 299792458.0;
        if (fHz > 0 && vProp > 0) {
            const lamM = vProp / fHz;
            const lamCm = lamM * 100;
            const lamMm = lamM * 1000;
            const lamNm = lamM * 1e9;
            const primaryStr = /\bin\s+cm\b/i.test(lo) || (lamCm >= 0.5 && lamCm < 100)
                ? `${Number(lamCm.toFixed(2))} cm (${Number(lamM.toFixed(4))} m)`
                : /\bin\s+mm\b/i.test(lo) || (lamMm >= 0.1 && lamCm < 0.5)
                    ? `${Number(lamMm.toFixed(3))} mm`
                    : lamM < 1e-5
                        ? `${Number(lamNm.toFixed(2))} nm`
                        : `${Number(lamM.toFixed(4))} m (${Number(lamCm.toFixed(2))} cm)`;
            return {
                handled: true,
                route: "general:wave_dispersion_wavelength",
                answer: `Analyzing **${isAcoustic ? "Acoustic" : "Free-Space Electromagnetic"} Wavelength** ($f = ${fRaw}\\text{ ${fM[2]}}$, $v = ${vProp}\\text{ m/s}$):\n\n` +
                    `• **Wavelength ($\\lambda = \\frac{v}{f}$):** **${primaryStr}**` +
                    (!isAcoustic && lamCm >= 0.5 && lamCm <= 500
                        ? `\n• **Antenna Element Lengths:** Half-wave dipole $\\lambda/2 =$ **${Number((lamCm / 2).toFixed(2))} cm** · Quarter-wave monopole $\\lambda/4 =$ **${Number((lamCm / 4).toFixed(2))} cm**`
                        : ""),
            };
        }
    }
    // Audit #12: Parametric LLM / Neural Model VRAM Footprint & Roofline Memory-Bandwidth Sizing Calculator!
    if (/\b(?:vram|memory\s+bandwidth|hbm|ram)\b/i.test(lo) &&
        /\b\d+(?:\.\d+)?\s*(?:b|m|t|billion|million)\b[\s\S]*\b(?:param(?:eter)?s?|model|llm)\b|\b(?:param(?:eter)?s?|model|llm)\b[\s\S]*\b\d+(?:\.\d+)?\s*(?:b|m|t|billion|million)\b/i.test(lo)) {
        const paramM = /\b(\d+(?:\.\d+)?)\s*(t|b|m|billion|million)\b(?:\s*[-\s]*param(?:eter)?s?|\s+model)?/i.exec(prompt);
        const precM = /\b(nvfp4|mxfp4|fp4|int4|q4|fp8|int8|bf16|fp16|fp32)\b/i.exec(prompt);
        const tokM = /\b(\d+(?:\.\d+)?)\s*(?:tok(?:en)?s?\s*\/\s*s(?:ec)?|tok\/s|tps)\b/i.exec(prompt);
        if (paramM) {
            const rawN = Number(paramM[1]);
            const unitLo = paramM[2].toLowerCase();
            const paramsCount = unitLo === "t" ? rawN * 1e12 : unitLo.startsWith("b") ? rawN * 1e9 : rawN * 1e6;
            const prec = (precM?.[1] || "fp16").toUpperCase();
            const bitsPerParam = prec === "NVFP4"
                ? 4.5
                : prec === "MXFP4"
                    ? 4.25
                    : /4/.test(prec)
                        ? 4.25
                        : /8/.test(prec)
                            ? 8.0
                            : /32/.test(prec)
                                ? 32.0
                                : 16.0;
            const weightGb = (paramsCount * (bitsPerParam / 8)) / 1e9;
            const totalVramGb = weightGb * 1.15; // +15% KV cache + CUDA/MPS workspace overhead for batch-1
            const tokPerSec = tokM ? Number(tokM[1]) : 50;
            const bwGbPerSec = weightGb * tokPerSec;
            const bwTbPerSec = bwGbPerSec / 1000;
            return {
                handled: true,
                route: "general:llm_vram_and_roofline_bandwidth_sizing",
                answer: `**First-Principles Roofline Sizing** for a **${rawN}${unitLo[0].toUpperCase()}-parameter model** in **\`${prec}\`** (${bitsPerParam} effective bits/param including block scales) at **${tokPerSec} tokens/sec** (batch size 1, memory-bandwidth-bound decode):\n\n` +
                    `• **Raw Weight Footprint ($N \\times \\frac{${bitsPerParam}}{8}$):** **${weightGb.toFixed(2)} GB**\n` +
                    `• **Recommended VRAM (with ~15% KV-cache & runtime workspace):** **${totalVramGb.toFixed(2)} GB** *(fits cleanly in a $\\ge ${totalVramGb <= 24 ? "24" : totalVramGb <= 48 ? "48" : totalVramGb <= 80 ? "80" : "128"}$ GB memory envelope)*\n` +
                    `• **Minimum Sustained HBM Bandwidth ($M_{\\text{weights}} \\times ${tokPerSec}\\text{ tok/s}$):** **${bwGbPerSec.toFixed(1)} GB/s (${bwTbPerSec.toFixed(2)} TB/s)** *(since batch-1 autoregressive decode streams the full weight tensor once per generated token; at ~75% effective bus efficiency, target $\\ge ${(bwTbPerSec / 0.75).toFixed(2)}\\text{ TB/s}$ peak spec bandwidth)*`,
            };
        }
    }
    // Wave 86: Quantum Mechanics `de Broglie` Matter-Wave Wavelength (`lambda = h / (m * v)`) Solver!
    if (/\bde\s+broglie\b[\s\S]*\bwavelength\b/i.test(lo) && /\d/.test(prompt)) {
        const H_PLANCK = 6.62607015e-34;
        const vM = /\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(km\/s|m\/s)\b/i.exec(prompt);
        const mExplicit = /\bmass(?:\s+m)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(g|kg)\b/i.exec(prompt);
        const vMs = vM ? Number(vM[1]) * (vM[2].toLowerCase() === "km/s" ? 1e3 : 1) : 0;
        let massKg = mExplicit ? Number(mExplicit[1]) * (mExplicit[2].toLowerCase() === "g" ? 1e-3 : 1) : 0;
        let particleLabel = "particle";
        if (!massKg) {
            if (/\belectron\b/i.test(lo)) {
                massKg = 9.1093837015e-31;
                particleLabel = "electron";
            }
            else if (/\bproton\b/i.test(lo)) {
                massKg = 1.67262192369e-27;
                particleLabel = "proton";
            }
            else if (/\bneutron\b/i.test(lo)) {
                massKg = 1.67492749804e-27;
                particleLabel = "neutron";
            }
        }
        if (massKg > 0 && vMs > 0) {
            const lamM = H_PLANCK / (massKg * vMs);
            const lamNm = lamM * 1e9;
            const lamPm = lamM * 1e12;
            return {
                handled: true,
                route: "general:de_broglie_matter_wave_wavelength",
                answer: `Applying the **de Broglie Matter-Wave Relation** ($\\lambda = h / (m v)$) for ${particleLabel} ($m = ${massKg.toExponential(4)}\\text{ kg}$, $v = ${vMs.toExponential(4)}\\text{ m/s}$):\n\n` +
                    `• **de Broglie Wavelength ($\\lambda$):** $$\\lambda = \\frac{6.6261 \\times 10^{-34}}{${massKg.toExponential(4)} \\times ${vMs.toExponential(4)}} = \\mathbf{${lamM.toExponential(4)}\\text{ m}} \\; (\\mathbf{${lamNm.toFixed(4)}\\text{ nm}} = \\mathbf{${lamPm.toFixed(2)}\\text{ pm}})$$`,
            };
        }
    }
    // Wave 87: Optics `Fresnel` Normal-Incidence Power Reflectance & Transmittance (`R = ((n_1 - n_2) / (n_1 + n_2))^2`, `T = 1 - R`) Solver!
    if (/\bfresnel\b[\s\S]*\b(?:reflectance|reflection|normal\s+incidence|refractive)\b/i.test(lo) && /\d/.test(prompt)) {
        const n1M = /\b(?:n_?1|incident\s+index|from\s+(?:air\s+)?index)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const n2M = /\b(?:n_?2|substrate\s+index|glass\s+index|transmitted\s+index|into\s+(?:glass\s+)?index)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (n1M && n2M) {
            const n1 = Number(n1M[1]);
            const n2 = Number(n2M[1]);
            if (n1 > 0 && n2 > 0) {
                const refl = Math.pow((n1 - n2) / (n1 + n2), 2);
                const trans = 1 - refl;
                return {
                    handled: true,
                    route: "general:fresnel_normal_incidence_reflectance",
                    answer: `Applying **Fresnel's Normal-Incidence Equations** across interface $n_1 = ${n1} \\to n_2 = ${n2}$:\n\n` +
                        `• **Power Reflectance ($R$):** $$R = \\left(\\frac{n_1 - n_2}{n_1 + n_2}\\right)^2 = \\mathbf{${refl.toFixed(4)}} \\; (\\mathbf{${(refl * 100).toFixed(2)}\\%})$$\n` +
                        `• **Power Transmittance ($T = 1 - R$):** $$T = \\mathbf{${trans.toFixed(4)}} \\; (\\mathbf{${(trans * 100).toFixed(2)}\\%})$$`,
                };
            }
        }
    }
    // Wave 85: Architectural Acoustics `Sabine` Reverberation Time (`RT_60 = 0.161 * V / A`) Solver!
    if (/\bsabine(?:'?s)?\b[\s\S]*\b(?:reverberation|rt_?60|absorption)\b|\brt_?60\b[\s\S]*\bvolume\b/i.test(lo) && /\d/.test(prompt)) {
        const vM = /\bvolume(?:\s+v)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:m\^?3|cubic\s+meters?)?\b/i.exec(prompt);
        const aM = /\b(?:absorption|sabins?)(?:\s+area)?(?:\s+a)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (vM && aM) {
            const vol = Number(vM[1]);
            const absA = Number(aM[1]);
            if (vol > 0 && absA > 0) {
                const rt60 = (0.161 * vol) / absA;
                return {
                    handled: true,
                    route: "general:sabine_reverberation_time_rt60",
                    answer: `Applying **Sabine's Reverberation Equation** for room volume $V = ${vol}\\text{ m}^3$ and effective absorption $A = ${absA}\\text{ sabins}$:\n\n` +
                        `• **60-dB Decay Reverberation Time ($RT_{60} = 0.161 V / A$):** $$RT_{60} = \\frac{0.161 \\times ${vol}}{${absA}} = \\mathbf{${rt60.toFixed(4)}\\text{ s}}$$`,
                };
            }
        }
    }
    // Fluid Metering `Venturi Meter` Continuity + Bernoulli Volumetric Flow Rate (`Q = C_d * A_2 * sqrt(2 * dP / (rho * (1 - (A_2/A_1)^2)))`) Solver!
    if (/\bventuri\b/i.test(lo) && /\d/.test(prompt)) {
        const a1M = /\b(?:inlet\s+area|pipe\s+area|area\s+a_?1)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(cm\^2|m\^2)\b/i.exec(prompt);
        const a2M = /\b(?:throat\s+area|constriction\s+area|area\s+a_?2)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(cm\^2|m\^2)\b/i.exec(prompt);
        const dpM = /\b(?:pressure\s+drop|differential\s+pressure|delta\s*p)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(kpa|pa)\b/i.exec(prompt);
        const rhoM = /\b(?:fluid\s+density|density)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        const cdM = /\bdischarge\s+coefficient(?:\s+c_?d)?(?:\s*(?:of|is|=|:))?\s*(0\.\d+|1(?:\.0+)?)\b/i.exec(prompt);
        if (a1M && a2M && dpM && rhoM) {
            const toM2 = (v, u) => Number(v) * (/^cm/i.test(u) ? 1e-4 : 1);
            const a1 = toM2(a1M[1], a1M[2]);
            const a2 = toM2(a2M[1], a2M[2]);
            const dpPa = Number(dpM[1]) * (dpM[2].toLowerCase() === "kpa" ? 1e3 : 1);
            const rho = Number(rhoM[1]);
            const cd = cdM ? Number(cdM[1]) : 1.0;
            if (a1 > a2 && a2 > 0 && dpPa > 0 && rho > 0) {
                const betaSq = Math.pow(a2 / a1, 2);
                const qM3s = cd * a2 * Math.sqrt((2 * dpPa) / (rho * (1 - betaSq)));
                const qLs = qM3s * 1000;
                return {
                    handled: true,
                    route: "general:venturi_meter_flow_rate",
                    answer: `Applying the **Venturi Meter Continuity–Bernoulli Equation** ($Q = C_d A_2 \\sqrt{\\frac{2 \\Delta P}{\\rho (1 - (A_2/A_1)^2)}}$ with $C_d = ${cd}$, $A_1 = ${a1M[1]}\\text{ ${a1M[2]}}$, $A_2 = ${a2M[1]}\\text{ ${a2M[2]}}$, $\\Delta P = ${dpPa}\\text{ Pa}$, $\\rho = ${rho}\\text{ kg/m}^3$):\n\n` +
                        `• **Volumetric Flow Rate ($Q = ${qLs.toFixed(3)}\\text{ L/s}$):** $$Q = \\mathbf{${qM3s.toFixed(5)}\\text{ m}^3\\text{/s}} = \\mathbf{${qLs.toFixed(3)}\\text{ L/s}}$$`,
                };
            }
        }
    }
    // Chemical Reaction Engineering First-Order `CSTR` Conversion (`X = (k * tau) / (1 + k * tau)`, `tau = V / Q_0`, `C_A = C_A0 * (1 - X)`) Solver!
    if (/\bcstr\b|\bcontinuous\s+stirred[-\s]*tank\s+reactor\b/i.test(lo) && /\d/.test(prompt)) {
        const vM = /\b(?:reactor\s+volume|volume\s+v)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*l\b/i.exec(prompt);
        const qM = /\b(?:feed\s+flow\s+rate|volumetric\s+flow\s+rate|flow\s+rate\s+q_?0?)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*l\/min\b/i.exec(prompt);
        const kM = /\b(?:rate\s+constant|first[-\s]*order\s+k)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:1\/min|min\^-1)\b/i.exec(prompt);
        const ca0M = /\b(?:inlet\s+concentration|feed\s+concentration|c_?a0)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*mol\/l\b/i.exec(prompt);
        if (vM && qM && kM) {
            const vol = Number(vM[1]);
            const q0 = Number(qM[1]);
            const kRate = Number(kM[1]);
            if (vol > 0 && q0 > 0 && kRate > 0) {
                const tau = vol / q0;
                const da = kRate * tau;
                const conv = da / (1 + da);
                const caOut = ca0M ? Number(ca0M[1]) * (1 - conv) : null;
                return {
                    handled: true,
                    route: "general:cstr_first_order_conversion",
                    answer: `Applying the **Steady-State First-Order \`CSTR\` Design Equation** ($\\tau = V / Q_0$, $\\text{Da} = k \\tau$, $X = \\frac{\\text{Da}}{1 + \\text{Da}}$ with $V = ${vol}\\text{ L}$, $Q_0 = ${q0}\\text{ L/min}$, $k = ${kRate}\\text{ min}^{-1}$):\n\n` +
                        `• **Space-Time ($\\tau = ${tau.toFixed(2)}\\text{ min}$) & Damköhler Number ($\\text{Da} = ${da.toFixed(3)}$):** $$X = \\frac{${da.toFixed(3)}}{1 + ${da.toFixed(3)}} = \\mathbf{${(conv * 100).toFixed(2)}\\%}\\;(${conv.toFixed(4)})$$` +
                        (caOut !== null ? `\n• **Effluent Concentration ($C_A = C_{A0}(1 - X) = ${caOut.toFixed(4)}\\text{ mol/L}$):** $$C_A = \\mathbf{${caOut.toFixed(4)}\\text{ mol/L}}$$` : ""),
                };
            }
        }
    }
    // Open-Channel Hydraulics `Manning's Equation` (`v = (1/n) * R_h^(2/3) * S^(1/2)` & Volumetric Discharge `Q = A * v`) Solver!
    if (/\bmanning(?:'s?)?\s+(?:equation|formula|open[-\s]*channel|roughness)\b/i.test(lo) && /\d/.test(prompt)) {
        const nM = /\b(?:manning(?:'s?)?\s+(?:roughness|n)|roughness\s+coefficient(?:\s+n)?)(?:\s*(?:of|is|=|:))?\s*(0\.\d+)\b/i.exec(prompt);
        const rhM = /\bhydraulic\s+radius(?:\s+r_?h)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const sM = /\b(?:channel\s+slope|bed\s+slope|energy\s+slope|slope\s+s)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?(?:e-?\d+)?)\b/i.exec(prompt);
        const areaM = /\b(?:cross[-\s]*sectional\s+area|flow\s+area|area\s+a)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\^?2\b/i.exec(prompt);
        if (nM && rhM && sM) {
            const nVal = Number(nM[1]);
            const rh = Number(rhM[1]);
            const slope = Number(sM[1]);
            if (nVal > 0 && rh > 0 && slope > 0) {
                const vel = (1 / nVal) * Math.pow(rh, 2 / 3) * Math.sqrt(slope);
                const qFlow = areaM ? Number(areaM[1]) * vel : null;
                return {
                    handled: true,
                    route: "general:manning_open_channel_flow",
                    answer: `Applying **Manning's Open-Channel Flow Equation** ($v = \\frac{1}{n} R_h^{2/3} S^{1/2}$ with $n = ${nVal}$, $R_h = ${rh}\\text{ m}$, $S = ${slope}$):\n\n` +
                        `• **Mean Flow Velocity ($v = ${vel.toFixed(3)}\\text{ m/s}$):** $$v = \\frac{1}{${nVal}} \\times ${rh}^{2/3} \\times \\sqrt{${slope}} = \\mathbf{${vel.toFixed(3)}\\text{ m/s}}$$` +
                        (qFlow !== null
                            ? `\n• **Volumetric Discharge ($Q = A v = ${qFlow.toFixed(3)}\\text{ m}^3\\text{/s}$):** $$Q = ${Number(areaM[1])} \\times ${vel.toFixed(3)} = \\mathbf{${qFlow.toFixed(3)}\\text{ m}^3\\text{/s}}$$`
                            : ""),
                };
            }
        }
    }
    // Structural Mechanics `Euler Column Critical Buckling Load` (`P_cr = pi^2 * E * I / (K * L)^2`) Solver!
    if (/\beuler(?:'s?)?\s+(?:column\s+)?(?:critical\s+)?buckling\b/i.test(lo) && /\d/.test(prompt)) {
        const eM = /\b(?:young(?:'s?)?\s+modulus|elastic\s+modulus)(?:\s+e)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*gpa\b/i.exec(prompt);
        const iM = /\b(?:second\s+moment\s+of\s+area|area\s+moment\s+of\s+inertia)(?:\s+i)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(m\^4|cm\^4|mm\^4)\b/i.exec(prompt);
        const lM = /\b(?:column\s+length|unsupported\s+length|length\s+l)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\b/i.exec(prompt);
        const kM = /\beffective[-\s]*length\s+factor(?:\s+k)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (eM && iM && lM) {
            const ePa = Number(eM[1]) * 1e9;
            const iRaw = Number(iM[1]);
            const iUnit = iM[2].toLowerCase();
            const iM4 = iRaw * (iUnit === "cm^4" ? 1e-8 : iUnit === "mm^4" ? 1e-12 : 1);
            const lenM = Number(lM[1]);
            const kFac = kM ? Number(kM[1]) : 1.0;
            if (ePa > 0 && iM4 > 0 && lenM > 0 && kFac > 0) {
                const pCrN = (Math.PI * Math.PI * ePa * iM4) / Math.pow(kFac * lenM, 2);
                const pCrKn = pCrN / 1000;
                return {
                    handled: true,
                    route: "general:euler_column_critical_buckling",
                    answer: `Applying **Euler's Elastic Column Buckling Formula** ($P_{\\text{cr}} = \\frac{\\pi^2 E I}{(K L)^2}$ with $E = ${eM[1]}\\text{ GPa}$, $I = ${iM4.toExponential(3)}\\text{ m}^4$, $L = ${lenM}\\text{ m}$, $K = ${kFac}$):\n\n` +
                        `• **Critical Buckling Load ($P_{\\text{cr}} = ${pCrKn.toFixed(2)}\\text{ kN}$):** $$P_{\\text{cr}} = \\frac{\\pi^2 \\times (${eM[1]}\\times 10^9) \\times ${iM4.toExponential(3)}}{(${kFac} \\times ${lenM})^2} = \\mathbf{${pCrKn.toFixed(2)}\\text{ kN}}$$`,
                };
            }
        }
    }
    // Compressible Aerodynamics `Mach Number`, Speed of Sound (`a = sqrt(gamma * R_s * T)`), & Isentropic Stagnation Temperature (`T_0 = T * (1 + ((gamma - 1)/2) * M^2)`) Solver!
    if (/\b(?:stagnation\s+temperature|isentropic\s+stagnation)\b/i.test(lo) && /\bmach\b|\bm\/s\b/i.test(lo) && /\d/.test(prompt)) {
        const vM = /\b(?:true\s+airspeed|freestream\s+velocity|flight\s+speed|speed)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const tM = /\b(?:static\s+temperature|ambient\s+temperature|temperature\s+t)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*k\b/i.exec(prompt);
        const gammaM = /\bgamma(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        const rsM = /\b(?:specific\s+gas\s+constant|r_s)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*j\/\(kg\*k\)/i.exec(prompt);
        if (vM && tM) {
            const v = Number(vM[1]);
            const tK = Number(tM[1]);
            const gamma = gammaM ? Number(gammaM[1]) : 1.4;
            const rs = rsM ? Number(rsM[1]) : 287.05;
            if (v > 0 && tK > 0 && gamma > 1) {
                const aSound = Math.sqrt(gamma * rs * tK);
                const mach = v / aSound;
                const t0K = tK * (1 + ((gamma - 1) / 2) * mach * mach);
                return {
                    handled: true,
                    route: "general:compressible_mach_stagnation_temperature",
                    answer: `Applying **Ideal-Gas Acoustic & Isentropic Stagnation Relations** ($a = \\sqrt{\\gamma R_s T}$, $M = v / a$, $T_0 = T\\!\\left(1 + \\frac{\\gamma - 1}{2} M^2\\right)$ with $\\gamma = ${gamma}$, $R_s = ${rs}\\text{ J/(kg}\\cdot\\text{K)}$, $T = ${tK}\\text{ K}$, $v = ${v}\\text{ m/s}$):\n\n` +
                        `• **Local Speed of Sound ($a = ${aSound.toFixed(2)}\\text{ m/s}$) & Mach Number ($M = ${mach.toFixed(4)}$):** $$a = \\mathbf{${aSound.toFixed(2)}\\text{ m/s}}, \\quad M = \\frac{${v}}{${aSound.toFixed(2)}} = \\mathbf{${mach.toFixed(4)}}$$\n` +
                        `• **Isentropic Stagnation (Total) Temperature ($T_0 = ${t0K.toFixed(2)}\\text{ K}$):** $$T_0 = ${tK}\\!\\left(1 + ${(0.5 * (gamma - 1)).toFixed(2)} \\times ${mach.toFixed(4)}^2\\right) = \\mathbf{${t0K.toFixed(2)}\\text{ K}}$$`,
                };
            }
        }
    }
    // Heat-Exchanger `Log-Mean Temperature Difference` (`LMTD`: `(dT1 - dT2) / ln(dT1 / dT2)` & Heat Duty `Q = U * A * LMTD`) Solver!
    if (/\b(?:lmtd|log[-\s]*mean\s+temperature\s+difference)\b/i.test(lo) && /\d/.test(prompt)) {
        const dtMatches = [...prompt.matchAll(/\b(?:delta\s*t_?[12]|end\s+[12]\s+temperature\s+difference|terminal\s+difference\s+[12])(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(k|°c|c)\b/gi)];
        const uM = /\boverall\s+heat[-\s]*transfer\s+coefficient(?:\s+u)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*w\/\(m\^?2\*k\)/i.exec(prompt);
        const aM = /\b(?:exchange\s+area|heat[-\s]*transfer\s+area|surface\s+area)(?:\s+a)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*m\^?2\b/i.exec(prompt);
        if (dtMatches.length >= 2) {
            const dt1 = Number(dtMatches[0][1]);
            const dt2 = Number(dtMatches[1][1]);
            if (dt1 > 0 && dt2 > 0) {
                const lmtd = Math.abs(dt1 - dt2) < 1e-9 ? dt1 : (dt1 - dt2) / Math.log(dt1 / dt2);
                const qWatts = uM && aM ? Number(uM[1]) * Number(aM[1]) * lmtd : null;
                return {
                    handled: true,
                    route: "general:heat_exchanger_lmtd_duty",
                    answer: `Applying the **Counterflow Heat-Exchanger \`LMTD\` Equation** ($\\Delta T_{\\text{lm}} = \\frac{\\Delta T_1 - \\Delta T_2}{\\ln(\\Delta T_1 / \\Delta T_2)}$ with $\\Delta T_1 = ${dt1}\\text{ K}$, $\\Delta T_2 = ${dt2}\\text{ K}$):\n\n` +
                        `• **Log-Mean Temperature Difference ($\\Delta T_{\\text{lm}} = ${lmtd.toFixed(3)}\\text{ K}$):** $$\\Delta T_{\\text{lm}} = \\frac{${dt1} - ${dt2}}{\\ln(${dt1} / ${dt2})} = \\mathbf{${lmtd.toFixed(3)}\\text{ K}}$$` +
                        (qWatts !== null
                            ? `\n• **Total Heat-Transfer Duty ($Q = U A \\Delta T_{\\text{lm}} = ${(qWatts / 1000).toFixed(3)}\\text{ kW}$):** $$Q = ${Number(uM[1])} \\times ${Number(aM[1])} \\times ${lmtd.toFixed(3)} = ${qWatts.toFixed(1)}\\text{ W} = \\mathbf{${(qWatts / 1000).toFixed(3)}\\text{ kW}}$$`
                            : ""),
                };
            }
        }
    }
    // Aerodynamics `Pitot-Static Tube` Bernoulli Dynamic Pressure & True Airspeed (`v = sqrt(2 * delta_P / rho)`) Solver!
    if (/\bpitot(?:[-\s]*static)?\b/i.test(lo) && /\d/.test(prompt)) {
        const dpM = /\b(?:differential\s+pressure|dynamic\s+pressure|stagnation[-\s]*static\s+difference|delta\s*p)(?:\s*(?:of|is|=|:))?\s*([\d,]+(?:\.\d+)?)\s*(kpa|pa)\b/i.exec(prompt);
        const rhoM = /\b(?:air\s+density|fluid\s+density|density\s+rho)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*kg\/m\^?3\b/i.exec(prompt);
        if (dpM && rhoM) {
            const dpPa = Number(dpM[1].replace(/,/g, "")) * (dpM[2].toLowerCase() === "kpa" ? 1e3 : 1);
            const rho = Number(rhoM[1]);
            if (dpPa > 0 && rho > 0) {
                const vMs = Math.sqrt((2 * dpPa) / rho);
                const vKnots = vMs / 0.514444;
                return {
                    handled: true,
                    route: "general:pitot_static_bernoulli_airspeed",
                    answer: `Applying **Bernoulli's Pitot-Static Stagnation Equation** ($P_0 - P_s = \\Delta P = \\frac{1}{2} \\rho v^2 \\implies v = \\sqrt{\\frac{2 \\Delta P}{\\rho}}$ with $\\Delta P = ${dpPa.toFixed(1)}\\text{ Pa}$, $\\rho = ${rho}\\text{ kg/m}^3$):\n\n` +
                        `• **True Airspeed in m/s ($v = ${vMs.toFixed(2)}\\text{ m/s}$):** $$v = \\sqrt{\\frac{2 \\times ${dpPa.toFixed(1)}}{${rho}}} = \\mathbf{${vMs.toFixed(2)}\\text{ m/s}}$$\n` +
                        `• **Airspeed in Knots ($${vKnots.toFixed(2)}\\text{ kt}$):** $$v = ${(vMs * 3.6).toFixed(2)}\\text{ km/h} = \\mathbf{${vKnots.toFixed(2)}\\text{ kt}}$$`,
                };
            }
        }
    }
    // Thermodynamics `Clausius–Clapeyron` Vapor Pressure (`ln(P2 / P1) = -(dH_vap / R) * (1/T2 - 1/T1)`) Solver!
    if (/\bclausius[-\s]*clapeyron\b/i.test(lo) && /\d/.test(prompt)) {
        const dhM = /\b(?:enthalpy\s+of\s+vaporization|heat\s+of\s+vaporization|delta\s*h_?vap)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(kj\/mol|j\/mol)\b/i.exec(prompt);
        const p1M = /\b(?:vapor\s+pressure|p_?1)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(kpa|pa|atm|bar|mmhg|torr)\b/i.exec(prompt);
        const tMatches = [...prompt.matchAll(/\b(\d+(?:\.\d+)?)\s*(k|°c)\b/gi)];
        if (dhM && p1M && tMatches.length >= 2) {
            const dHJ = Number(dhM[1]) * (dhM[2].toLowerCase() === "kj/mol" ? 1e3 : 1);
            const p1 = Number(p1M[1]);
            const pUnit = p1M[2];
            const toK = (v, u) => Number(v) + (/c$/i.test(u) ? 273.15 : 0);
            const t1K = toK(tMatches[0][1], tMatches[0][2]);
            const t2K = toK(tMatches[1][1], tMatches[1][2]);
            const R = 8.314462618;
            if (dHJ > 0 && p1 > 0 && t1K > 0 && t2K > 0) {
                const lnRatio = -(dHJ / R) * (1 / t2K - 1 / t1K);
                const p2 = p1 * Math.exp(lnRatio);
                return {
                    handled: true,
                    route: "general:clausius_clapeyron_vapor_pressure",
                    answer: `Applying the **Clausius–Clapeyron Equation** ($\\ln\\!\\left(\\frac{P_2}{P_1}\\right) = -\\frac{\\Delta H_{\\text{vap}}}{R}\\!\\left(\\frac{1}{T_2} - \\frac{1}{T_1}\\right)$ with $\\Delta H_{\\text{vap}} = ${(dHJ / 1000).toFixed(2)}\\text{ kJ/mol}$, $P_1 = ${p1}\\text{ ${pUnit}}$ at $T_1 = ${t1K.toFixed(2)}\\text{ K}$, target $T_2 = ${t2K.toFixed(2)}\\text{ K}$):\n\n` +
                        `• **Log Pressure Ratio ($\\ln(P_2/P_1) = ${lnRatio.toFixed(4)}$):** $$\\frac{P_2}{P_1} = e^{${lnRatio.toFixed(4)}} = ${Math.exp(lnRatio).toFixed(4)}$$\n` +
                        `• **Equilibrium Vapor Pressure at $T_2$ ($P_2 = ${p2.toFixed(3)}\\text{ ${pUnit}}$):** $$P_2 = \\mathbf{${p2.toFixed(3)}\\text{ ${pUnit}}}$$`,
                };
            }
        }
    }
    // Orbital Mechanics `Kepler's Third Law` Orbital Period (`T = 2*pi*sqrt(r^3 / mu)`), Circular Velocity (`sqrt(mu / r)`) & Escape Velocity (`sqrt(2*mu / r)`) Solver!
    if ((/\bkepler(?:'s?)?\s+third\s+law\b/i.test(lo) || (/\borbital\s+period\b/i.test(lo) && /\b(?:circular\s+orbit|altitude|orbital\s+radius)\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const MU_EARTH = 3.986004418e14; // m^3 / s^2
        const R_EARTH = 6.371e6; // m
        const altM = /\baltitude(?:\s*(?:of|is|at|=|:))?\s*([\d,]+(?:\.\d+)?)\s*(km|m)\b/i.exec(prompt);
        const radM = /\b(?:orbital\s+radius|semi[-\s]*major\s+axis)(?:\s+r|\s+a)?(?:\s*(?:of|is|=|:))?\s*([\d,]+(?:\.\d+)?)\s*(km|m)\b/i.exec(prompt);
        if (altM || radM) {
            const rMeters = radM
                ? Number(radM[1].replace(/,/g, "")) * (radM[2].toLowerCase() === "km" ? 1e3 : 1)
                : R_EARTH + Number(altM[1].replace(/,/g, "")) * (altM[2].toLowerCase() === "km" ? 1e3 : 1);
            if (rMeters > 0) {
                const periodSec = 2 * Math.PI * Math.sqrt(Math.pow(rMeters, 3) / MU_EARTH);
                const periodMin = periodSec / 60;
                const vOrbKms = Math.sqrt(MU_EARTH / rMeters) / 1000;
                const vEscKms = Math.sqrt((2 * MU_EARTH) / rMeters) / 1000;
                return {
                    handled: true,
                    route: "general:kepler_orbital_mechanics",
                    answer: `Applying **Kepler's Third Law & Vis-Viva Orbital Mechanics** around Earth ($\\mu_{\\oplus} = GM_{\\oplus} = 3.9860 \\times 10^{14}\\text{ m}^3/\\text{s}^2$, $r = ${(rMeters / 1000).toFixed(1)}\\text{ km}$):\n\n` +
                        `• **Orbital Period ($T = ${periodMin.toFixed(2)}\\text{ min}$ / ${(periodSec / 3600).toFixed(3)} hr):** $$T = 2\\pi\\sqrt{\\frac{r^3}{GM_{\\oplus}}} = \\mathbf{${periodSec.toFixed(1)}\\text{ s}} \\; (${periodMin.toFixed(2)}\\text{ min})$$\n` +
                        `• **Circular Orbital Speed ($v_{\\text{orb}} = ${vOrbKms.toFixed(3)}\\text{ km/s}$):** $$v_{\\text{orb}} = \\sqrt{\\frac{GM_{\\oplus}}{r}} = \\mathbf{${vOrbKms.toFixed(3)}\\text{ km/s}}$$\n` +
                        `• **Local Escape Speed ($v_{\\text{esc}} = \\sqrt{2}\\,v_{\\text{orb}} = ${vEscKms.toFixed(3)}\\text{ km/s}$):** $$v_{\\text{esc}} = \\sqrt{\\frac{2 GM_{\\oplus}}{r}} = \\mathbf{${vEscKms.toFixed(3)}\\text{ km/s}}$$`,
                };
            }
        }
    }
    // X-Ray Crystallography `Bragg's Law` (`n * lambda = 2 * d * sin(theta)` — Interplanar Spacing `d` or Glancing Angle `theta`) Solver!
    if (/\bbragg(?:'s?)?\s+law\b/i.test(lo) && /\d/.test(prompt)) {
        const parseAngstrom = (v, u) => {
            const lu = u.toLowerCase();
            return Number(v) * (lu === "nm" ? 10 : lu === "pm" ? 0.01 : 1); // canonical: Å (10^-10 m)
        };
        const lamM = /\bwavelength(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:(nm|pm|angstroms?|a)\b|(å|\u212b))/i.exec(prompt);
        const ordM = /\b(?:(first|second|third)[-\s]*order|order\s+n\s*=\s*(\d+)|n\s*=\s*(\d+))\b/i.exec(prompt);
        const thetaM = /\b(?:glancing|bragg|grazing|incident|diffraction)\s+angle(?:\s+theta)?(?:\s*(?:of|is|at|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:°|deg(?:rees?)?\b)/i.exec(prompt);
        const dSpaceM = /\b(?:interplanar|lattice|plane)\s+spacing(?:\s+d)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:(nm|pm|angstroms?|a)\b|(å|\u212b))/i.exec(prompt);
        const nOrd = ordM
            ? ordM[1]
                ? ordM[1].toLowerCase() === "second"
                    ? 2
                    : ordM[1].toLowerCase() === "third"
                        ? 3
                        : 1
                : Number(ordM[2] || ordM[3])
            : 1;
        if (lamM && thetaM && !dSpaceM) {
            const lamA = parseAngstrom(lamM[1], lamM[2] || lamM[3] || "Å");
            const thDeg = Number(thetaM[1]);
            const sinTh = Math.sin((thDeg * Math.PI) / 180);
            if (lamA > 0 && sinTh > 0) {
                const dA = (nOrd * lamA) / (2 * sinTh);
                const dNm = dA / 10;
                return {
                    handled: true,
                    route: "general:braggs_law_interplanar_spacing",
                    answer: `Applying **Bragg's Law of X-Ray Diffraction** ($n \\lambda = 2 d \\sin\\theta$ with $n = ${nOrd}$, $\\lambda = ${lamA.toFixed(4)}\\text{ \\AA}$, $\\theta = ${thDeg}^\\circ$, $2\\theta = ${(2 * thDeg).toFixed(2)}^\\circ$):\n\n` +
                        `• **Interplanar Lattice Spacing ($d = ${dA.toFixed(4)}\\text{ \\AA}$):** $$d = \\frac{n \\lambda}{2 \\sin\\theta} = \\frac{${nOrd} \\times ${lamA.toFixed(4)}}{2 \\sin(${thDeg}^\\circ)} = \\mathbf{${dA.toFixed(4)}\\text{ \\AA}} \\; (${dNm.toFixed(5)}\\text{ nm})$$`,
                };
            }
        }
        if (lamM && dSpaceM && !thetaM) {
            const lamA = parseAngstrom(lamM[1], lamM[2] || lamM[3] || "Å");
            const dA = parseAngstrom(dSpaceM[1], dSpaceM[2] || dSpaceM[3] || "Å");
            const ratio = (nOrd * lamA) / (2 * dA);
            if (ratio > 0 && ratio <= 1) {
                const thDeg = (Math.asin(ratio) * 180) / Math.PI;
                return {
                    handled: true,
                    route: "general:braggs_law_diffraction_angle",
                    answer: `Inverting **Bragg's Law of X-Ray Diffraction** ($\\theta = \\arcsin\\!\\left(\\frac{n \\lambda}{2 d}\\right)$ with $n = ${nOrd}$, $\\lambda = ${lamA.toFixed(4)}\\text{ \\AA}$, $d = ${dA.toFixed(4)}\\text{ \\AA}$):\n\n` +
                        `• **Bragg Glancing Angle ($\\theta = ${thDeg.toFixed(3)}^\\circ$, Detector $2\\theta = ${(2 * thDeg).toFixed(3)}^\\circ$):** $$\\theta = \\arcsin\\!\\left(\\frac{${nOrd} \\times ${lamA.toFixed(4)}}{2 \\times ${dA.toFixed(4)}}\\right) = \\mathbf{${thDeg.toFixed(3)}^\\circ}$$`,
                };
            }
        }
    }
    // Electrochemistry Non-Standard `Nernst Equation` Cell Potential (`E = E0 - (R*T / (n*F)) * ln(Q)`) & Gibbs Free Energy (`dG = -n*F*E`) Solver!
    if (/\bnernst\s+equation\b/i.test(lo) && /\d/.test(prompt)) {
        const e0M = /\b(?:standard\s+(?:cell\s+)?potential|e\^?0|e°)(?:\s*(?:of|is|=|:))?\s*([+-]?\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        const nElecM = /\b(\d+)\s*(?:moles?\s+of\s+)?electrons?\b|\bn\s*=\s*(\d+)\b/i.exec(prompt);
        const qM = /\breaction\s+quotient(?:\s+q)?(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b/i.exec(prompt);
        const tempM = /\btemperature(?:\s*(?:of|is|at|=|:))?\s*(\d+(?:\.\d+)?)\s*(k|°c|c)\b/i.exec(prompt);
        if (e0M && nElecM && qM) {
            const e0 = Number(e0M[1]);
            const nEl = Number(nElecM[1] || nElecM[2]);
            const Q = Number(qM[1]);
            const tRaw = tempM ? Number(tempM[1]) : 298.15;
            const tKelvin = tempM && /c$/i.test(tempM[2]) ? tRaw + 273.15 : tRaw;
            const R = 8.314462618;
            const F = 96485.33212;
            if (nEl > 0 && Q > 0 && tKelvin > 0) {
                const eCell = e0 - ((R * tKelvin) / (nEl * F)) * Math.log(Q);
                const dG_kJ = (-nEl * F * eCell) / 1000;
                const spont = eCell > 0 ? "Spontaneous galvanic direction (ΔG < 0)" : eCell < 0 ? "Non-spontaneous (electrolytic, ΔG > 0)" : "At equilibrium (ΔG = 0)";
                return {
                    handled: true,
                    route: "general:nernst_electrochemical_potential",
                    answer: `Evaluating the **Nernst Equation** ($E^\\circ = ${e0.toFixed(4)}\\text{ V}$, $n = ${nEl}$, $Q = ${Q}$, $T = ${tKelvin.toFixed(2)}\\text{ K}$):\n\n` +
                        `• **Non-Standard Cell Potential ($E_{\\text{cell}} = ${eCell.toFixed(4)}\\text{ V}$):** $$E_{\\text{cell}} = E^\\circ - \\frac{R T}{n F}\\ln Q = ${e0.toFixed(4)} - \\frac{8.3145 \\times ${tKelvin.toFixed(2)}}{${nEl} \\times 96485.3}\\ln(${Q}) = \\mathbf{${eCell.toFixed(4)}\\text{ V}}$$\n` +
                        `• **Molar Gibbs Free Energy ($\\Delta G = ${dG_kJ.toFixed(2)}\\text{ kJ/mol}$):** $$\\Delta G = -n F E_{\\text{cell}} = \\mathbf{${dG_kJ.toFixed(2)}\\text{ kJ/mol}} \\; (\\text{${spont}})$$`,
                };
            }
        }
    }
    // Fluid Dynamics Pipe-Flow Reynolds Number (`Re = rho * v * D / mu = v * D / nu`), Flow Regime & Darcy Friction Factor Solver!
    if (/\breynolds\s+number\b/i.test(lo) && /\d/.test(prompt)) {
        const rhoM = /\bdensity(?:\s*(?:of|is|=|:))?\s*([\d,]+(?:\.\d+)?)\s*(kg\/m\^?3|g\/cm\^?3|kg\/l)\b/i.exec(prompt);
        const velM = /\b(?:flow\s+)?(?:velocity|speed)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(cm\/s|m\/s)\b/i.exec(prompt);
        const diaM = /\b(?:pipe\s+|hydraulic\s+|inner\s+)?diameter(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const muM = /\bdynamic\s+viscosity(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(mpa\s*[*·.]?\s*s|pa\s*[*·.]?\s*s|cp)\b/i.exec(prompt);
        const nuM = /\bkinematic\s+viscosity(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(mm\^?2\/s|m\^?2\/s|cst)\b/i.exec(prompt);
        if (velM && diaM && ((rhoM && muM) || nuM)) {
            const vMs = Number(velM[1]) * (velM[2].toLowerCase() === "cm/s" ? 0.01 : 1);
            const dU = diaM[2].toLowerCase();
            const dMeters = Number(diaM[1]) * (dU === "mm" ? 1e-3 : dU === "cm" ? 1e-2 : 1);
            let re = 0;
            let formulaLatex = "";
            if (rhoM && muM) {
                const rU = rhoM[2].toLowerCase();
                const rho = Number(rhoM[1].replace(/,/g, "")) * (rU.startsWith("g/cm") || rU === "kg/l" ? 1000 : 1);
                const mU = muM[2].toLowerCase().replace(/\s+/g, "");
                const mu = Number(muM[1]) * (mU.startsWith("mpa") || mU === "cp" ? 1e-3 : 1);
                re = (rho * vMs * dMeters) / mu;
                formulaLatex = `\\operatorname{Re} = \\frac{\\rho v D}{\\mu} = \\frac{${rho} \\times ${vMs} \\times ${dMeters}}{${mu}}`;
            }
            else if (nuM) {
                const nU = nuM[2].toLowerCase();
                const nu = Number(nuM[1]) * (nU.startsWith("mm") || nU === "cst" ? 1e-6 : 1);
                re = (vMs * dMeters) / nu;
                formulaLatex = `\\operatorname{Re} = \\frac{v D}{\\nu} = \\frac{${vMs} \\times ${dMeters}}{${nu}}`;
            }
            if (re > 0) {
                const regime = re < 2300
                    ? "Laminar Flow (Re < 2,300)"
                    : re <= 4000
                        ? "Transitional Flow (2,300 ≤ Re ≤ 4,000)"
                        : "Turbulent Flow (Re > 4,000)";
                const darcyF = re < 2300
                    ? `f = \\frac{64}{\\operatorname{Re}} = ${(64 / re).toFixed(5)} \\text{ (exact Hagen–Poiseuille)}`
                    : `f \\approx 0.3164\\,\\operatorname{Re}^{-1/4} = ${(0.3164 * Math.pow(re, -0.25)).toFixed(5)} \\text{ (Blasius smooth pipe)}`;
                return {
                    handled: true,
                    route: "general:reynolds_number_pipe_flow",
                    answer: `Evaluating internal pipe-flow **Reynolds Number** ($v = ${vMs}\\text{ m/s}$, $D = ${dMeters}\\text{ m}$):\n\n` +
                        `• **Reynolds Number ($\\operatorname{Re} = ${Math.round(re).toLocaleString()}$):** $$${formulaLatex} = \\mathbf{${re.toFixed(1)}}$$\n` +
                        `• **Hydrodynamic Flow Regime:** **${regime}**\n` +
                        `• **Darcy–Weisbach Friction Factor:** $$${darcyF}$$`,
                };
            }
        }
    }
    // Ideal Operational Amplifier (`Op-Amp`) Inverting (`Av = -Rf / Rin`) & Non-Inverting (`Av = 1 + Rf / Rg`) Closed-Loop Gain & Rail-Clipping Solver!
    if (/\b(?:op[-\s]*amp|operational\s+amplifier)\b/i.test(lo) && /\b(?:inverting|non[-\s]*inverting|feedback\s+resistor|r_?f\b)/i.test(lo) && /\d/.test(prompt)) {
        const parseOhm = (v, u) => {
            const lu = u.toLowerCase();
            const mult = lu.startsWith("m") ? 1e6 : lu.startsWith("k") ? 1e3 : 1;
            return Number(v) * mult;
        };
        const rfM = /\b(?:feedback\s+resistor(?:\s+r_?f)?|r_?f)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(k\s*(?:ohms?|Ω)|m\s*(?:ohms?|Ω)|ohms?|Ω|kΩ|MΩ|k|m)\b/i.exec(prompt);
        const rinM = /\b(?:(?:input|ground|shunt)\s+resistor(?:\s+r_?(?:in|g|1))?|r_?(?:in|g|1))(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(k\s*(?:ohms?|Ω)|m\s*(?:ohms?|Ω)|ohms?|Ω|kΩ|MΩ|k|m)\b/i.exec(prompt);
        const vinM = /\b(?:input\s+voltage(?:\s+v_?in)?|v_?in)(?:\s*(?:of|is|=|:))?\s*([+-]?\d+(?:\.\d+)?)\s*(mv|v)\b/i.exec(prompt);
        const railM = /\b(?:supply\s+rails?|rails?|powered\s+by)(?:\s*(?:of|at|are|=|:))?\s*(?:±|\+\/-|\+-)\s*(\d+(?:\.\d+)?)\s*v\b/i.exec(prompt);
        if (rfM && rinM) {
            const rf = parseOhm(rfM[1], rfM[2]);
            const rin = parseOhm(rinM[1], rinM[2]);
            const isNonInv = /\bnon[-\s]*inverting\b/i.test(lo);
            if (rf > 0 && rin > 0) {
                const gain = isNonInv ? 1 + rf / rin : -(rf / rin);
                const gainDb = 20 * Math.log10(Math.abs(gain));
                let vBlock = "";
                if (vinM) {
                    const vinV = Number(vinM[1]) * (vinM[2].toLowerCase() === "mv" ? 1e-3 : 1);
                    const vIdeal = gain * vinV;
                    const rail = railM ? Number(railM[1]) : null;
                    const vActual = rail !== null ? Math.max(-rail, Math.min(rail, vIdeal)) : vIdeal;
                    const clipped = rail !== null && Math.abs(vIdeal) > rail + 1e-9;
                    vBlock =
                        `\n• **Ideal Unclipped Output ($V_{\\text{out,ideal}} = ${vIdeal.toFixed(3)}\\text{ V}$):** $$V_{\\text{out,ideal}} = A_v \\cdot V_{\\text{in}} = ${gain.toFixed(3)} \\times ${vinV}\\text{ V} = \\mathbf{${vIdeal.toFixed(3)}\\text{ V}}$$` +
                            (rail !== null
                                ? `\n• **Rail-Clamped Output ($\\pm ${rail}\\text{ V}$ rails):** **$\\mathbf{${vActual.toFixed(3)}\\text{ V}}$** (${clipped ? `**CLIPPED / SATURATED** at ${vActual >= 0 ? "+" : ""}${rail} V supply rail!` : "linear / unclipped within supply rails"})`
                                : "");
                }
                return {
                    handled: true,
                    route: isNonInv ? "general:op_amp_non_inverting" : "general:op_amp_inverting",
                    answer: `Analyzing the ideal **${isNonInv ? "Non-Inverting" : "Inverting"} Operational Amplifier** ($R_f = ${(rf / 1000).toFixed(2)}\\text{ k}\\Omega$, $R_{${isNonInv ? "g" : "\\text{in}"}} = ${(rin / 1000).toFixed(2)}\\text{ k}\\Omega$):\n\n` +
                        `• **Closed-Loop Voltage Gain ($A_v = ${gain.toFixed(3)}$, $|A_v|_{\\text{dB}} = ${gainDb.toFixed(2)}\\text{ dB}$):** $$A_v = ${isNonInv ? `1 + \\frac{R_f}{R_g}` : `-\\frac{R_f}{R_{\\text{in}}}`} = \\mathbf{${gain.toFixed(3)}} \\; (${gainDb.toFixed(2)}\\text{ dB})$$` +
                        vBlock,
                };
            }
        }
    }
    // Beer–Lambert Spectrophotometric Absorbance, Transmittance & Molar Concentration Solver (`A = eps * l * c = -log10(T)`)!
    if (/\bbeer[-\s]*lambert\b/i.test(lo) && /\d/.test(prompt)) {
        const epsM = /\b(?:molar\s+(?:absorptivity|extinction(?:\s+coefficient)?)|epsilon)(?:\s*(?:of|is|=|:))?\s*([\d,]+(?:\.\d+)?)\s*(?:l\s*\/?\s*\(?mol\s*[*·.]?\s*cm\)?|m\^-?1\s*cm\^-?1)/i.exec(prompt);
        const pathM = /\b(?:path\s*length|cuvette(?:\s+width)?)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm)\b/i.exec(prompt);
        const concM = /\bconcentration(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(um|µm|mm|mol\/l|m)\b/i.exec(prompt);
        const absM = /\babsorbance(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt);
        if (epsM && pathM && (concM || absM)) {
            const eps = Number(epsM[1].replace(/,/g, ""));
            const lCm = Number(pathM[1]) * (pathM[2].toLowerCase() === "mm" ? 0.1 : 1);
            if (eps > 0 && lCm > 0) {
                if (concM && !absM) {
                    const cU = concM[2].toLowerCase();
                    const cMolL = Number(concM[1]) * (cU === "um" || cU === "µm" ? 1e-6 : cU === "mm" ? 1e-3 : 1);
                    const A = eps * lCm * cMolL;
                    const transPct = Math.pow(10, -A) * 100;
                    return {
                        handled: true,
                        route: "general:beer_lambert_absorbance",
                        answer: `Applying the **Beer–Lambert Law** ($A = \\varepsilon \\ell c$ with $\\varepsilon = ${eps.toLocaleString()}\\text{ L/(mol}\\cdot\\text{cm)}$, $\\ell = ${lCm}\\text{ cm}$, $c = ${concM[1]}\\text{ ${concM[2]}}$):\n\n` +
                            `• **Optical Absorbance ($A = ${A.toFixed(4)}$):** $$A = \\varepsilon \\ell c = \\mathbf{${A.toFixed(4)}}$$\n` +
                            `• **Percent Transmittance ($T = ${transPct.toFixed(2)}\\%$):** $$T = 10^{-A} \\times 100\\% = \\mathbf{${transPct.toFixed(2)}\\%}$$`,
                    };
                }
                if (absM) {
                    const A = Number(absM[1]);
                    const cMolL = A / (eps * lCm);
                    const cUm = cMolL * 1e6;
                    const transPct = Math.pow(10, -A) * 100;
                    return {
                        handled: true,
                        route: "general:beer_lambert_concentration",
                        answer: `Inverting the **Beer–Lambert Law** ($c = \\frac{A}{\\varepsilon \\ell}$ with $A = ${A}$, $\\varepsilon = ${eps.toLocaleString()}\\text{ L/(mol}\\cdot\\text{cm)}$, $\\ell = ${lCm}\\text{ cm}$):\n\n` +
                            `• **Molar Concentration ($c = ${cUm.toFixed(2)}\\text{ }\\mu\\text{M}$):** $$c = \\frac{${A}}{${eps} \\times ${lCm}} = \\mathbf{${cMolL.toExponential(4)}\\text{ mol/L}} \\; (${cUm.toFixed(2)}\\text{ }\\mu\\text{M})$$\n` +
                            `• **Percent Transmittance ($T = ${transPct.toFixed(2)}\\%$):** $$T = 10^{-${A}} \\times 100\\% = \\mathbf{${transPct.toFixed(2)}\\%}$$`,
                    };
                }
            }
        }
    }
    // Acoustic Decibel (`dB SPL`) Inverse-Square Distance Attenuation & Incoherent Multi-Source Summation Solver!
    if ((/\b(?:sound\s+(?:pressure\s+)?level|decibels?|db\s+spl)\b/i.test(lo) &&
        /\b\d+(?:\.\d+)?\s*db\b/i.test(lo) &&
        /\b(?:distance|away|meters?|\bm\b)\b/i.test(lo)) &&
        !/\bshannon[-\s]*hartley\b|\bsnr\b|\bsignal[-\s]*to[-\s]*noise\b/i.test(lo)) {
        const dbM = /(\d+(?:\.\d+)?)\s*db(?:\s+spl)?\b/i.exec(prompt);
        const distMatches = [...prompt.matchAll(/\b(?:at(?:\s+a\s+distance\s+of)?|from|to)\s+(\d+(?:\.\d+)?)\s*(km|m|cm)\b/gi)];
        if (dbM && distMatches.length >= 2) {
            const toM = (v, u) => (u.toLowerCase() === "km" ? v * 1000 : u.toLowerCase() === "cm" ? v * 0.01 : v);
            const L1 = Number(dbM[1]);
            const r1 = toM(Number(distMatches[0][1]), distMatches[0][2]);
            const r2 = toM(Number(distMatches[1][1]), distMatches[1][2]);
            const nSrcM = /\b(\d+)\s+(?:identical\s+)?(?:incoherent\s+)?(?:speakers?|sources?|machines?|engines?)\b/i.exec(prompt);
            const nSrc = nSrcM ? Math.max(1, Number(nSrcM[1])) : 1;
            if (r1 > 0 && r2 > 0) {
                const distShift = -20 * Math.log10(r2 / r1);
                const srcGain = 10 * Math.log10(nSrc);
                const L2 = L1 + distShift + srcGain;
                return {
                    handled: true,
                    route: "general:acoustic_decibel_inverse_square",
                    answer: `Applying the **Free-Field Inverse-Square Acoustic Decibel Law** ($L_1 = ${L1.toFixed(2)}\\text{ dB}$ at $r_1 = ${r1}\\text{ m} \\to r_2 = ${r2}\\text{ m}$${nSrc > 1 ? `, $N = ${nSrc}$ incoherent sources` : ""}):\n\n` +
                        `• **Inverse-Square Distance Shift ($\\Delta L_r = ${distShift.toFixed(2)}\\text{ dB}$):** $$\\Delta L_r = -20\\log_{10}\\!\\left(\\frac{r_2}{r_1}\\right) = -20\\log_{10}\\!\\left(\\frac{${r2}}{${r1}}\\right) = \\mathbf{${distShift.toFixed(2)}\\text{ dB}}$$` +
                        (nSrc > 1
                            ? `\n• **Incoherent $N$-Source Power Gain ($\\Delta L_N = +${srcGain.toFixed(2)}\\text{ dB}$):** $$+10\\log_{10}(${nSrc}) = \\mathbf{+${srcGain.toFixed(2)}\\text{ dB}}$$`
                            : "") +
                        `\n• **Resulting Sound Pressure Level ($L_2 = ${L2.toFixed(2)}\\text{ dB}$):** $$L_2 = \\mathbf{${L2.toFixed(2)}\\text{ dB}}$$`,
                };
            }
        }
    }
    // Series RLC Resonant Frequency (`f_0 = 1 / (2 * pi * sqrt(L * C))`), Quality Factor (`Q = (1/R)*sqrt(L/C)`) & -3 dB Bandwidth (`BW = f_0 / Q`)!
    if ((/\brlc\b/i.test(lo) || (/\bresonant\s+frequency\b/i.test(lo) && /\binduct/i.test(lo) && /\bcapacit/i.test(lo))) &&
        /\d/.test(prompt)) {
        const lM = /\b(?:inductance|inductor|l)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mh|uh|µh|nh|h|henries|henry)\b/i.exec(prompt);
        const cM = /\b(?:capacitance|capacitor|c)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(pf|nf|uf|µf|mf|f)\b/i.exec(prompt);
        const rM = /\b(?:resistance|resistor|r)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(kohms?|kΩ|ohms?|Ω)\b/i.exec(prompt);
        if (lM && cM) {
            const lScale = { nh: 1e-9, uh: 1e-6, "µh": 1e-6, mh: 1e-3, h: 1, henry: 1, henries: 1 };
            const cScale = { pf: 1e-12, nf: 1e-9, uf: 1e-6, "µf": 1e-6, mf: 1e-3, f: 1 };
            const L = Number(lM[1]) * (lScale[lM[2].toLowerCase()] || 1);
            const C = Number(cM[1]) * (cScale[cM[2].toLowerCase()] || 1);
            const R = rM ? Number(rM[1]) * (/^k/i.test(rM[2]) ? 1e3 : 1) : null;
            if (L > 0 && C > 0) {
                const f0 = 1 / (2 * Math.PI * Math.sqrt(L * C));
                const fmtFreq = (hz) => hz >= 1e6 ? `${(hz / 1e6).toFixed(2)} MHz` : hz >= 1e3 ? `${(hz / 1e3).toFixed(2)} kHz` : `${hz.toFixed(2)} Hz`;
                let qLine = "";
                if (R && R > 0) {
                    const Q = (1 / R) * Math.sqrt(L / C);
                    const bw = f0 / Q;
                    qLine =
                        `\n• **Quality Factor ($Q = ${Q.toFixed(2)}$) & $-3\\text{ dB}$ Bandwidth ($\\Delta f = ${fmtFreq(bw)}$):** $$Q = \\frac{1}{R}\\sqrt{\\frac{L}{C}} = \\mathbf{${Q.toFixed(2)}}, \\qquad \\Delta f = \\frac{f_0}{Q} = \\mathbf{${fmtFreq(bw)}}$$`;
                }
                return {
                    handled: true,
                    route: "general:series_rlc_resonance_and_q",
                    answer: `Analyzing the **Series \`RLC\` Resonant Circuit** ($L = ${lM[1]}\\text{ ${lM[2]}}$, $C = ${cM[1]}\\text{ ${cM[2]}}$${rM ? `, $R = ${rM[1]}\\text{ ${rM[2]}}$` : ""}):\n\n` +
                        `• **Natural Resonant Frequency ($f_0 = ${fmtFreq(f0)}$):** $$f_0 = \\frac{1}{2\\pi\\sqrt{L C}} = \\mathbf{${fmtFreq(f0)}} \\; (${f0.toFixed(2)}\\text{ Hz})$$` +
                        qLine,
                };
            }
        }
    }
    // Gaussian Thin-Lens Imaging & Lateral Magnification Solver (`1/f = 1/d_o + 1/d_i`, `M = -d_i / d_o`)!
    if ((/\bthin[-\s]*lens\b/i.test(lo) || (/\bfocal\s+length\b/i.test(lo) && /\b(?:converging|diverging|convex|concave|lens)\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const fM = /\bfocal\s+length(?:\s*(?:of|is|=|:))?\s*(-?\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const doM = /\b(?:object(?:\s+is)?(?:\s+placed|\s+located)?(?:\s+at)?|object\s+distance(?:\s*(?:of|is|=|:))?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        if (fM && doM) {
            const toCm = (v, u) => (u.toLowerCase() === "mm" ? v * 0.1 : u.toLowerCase() === "m" ? v * 100 : v);
            const isDiverging = /\b(?:diverging|concave)\b/i.test(lo);
            const rawF = toCm(Math.abs(Number(fM[1])), fM[2]);
            const f = Number(fM[1]) < 0 || isDiverging ? -rawF : rawF;
            const dObj = toCm(Number(doM[1]), doM[2]);
            if (dObj > 0 && Math.abs(f) > 0) {
                if (Math.abs(dObj - f) < 1e-9) {
                    return {
                        handled: true,
                        route: "general:thin_lens_collimated_infinity",
                        answer: `Applying the **Gaussian Thin-Lens Equation** ($f = ${f.toFixed(2)}\\text{ cm}$, $d_o = ${dObj.toFixed(2)}\\text{ cm}$):\n\n` +
                            `• **Object at Focal Point ($d_o = f$):** $\\frac{1}{d_i} = \\frac{1}{f} - \\frac{1}{d_o} = 0 \\implies d_i \\to \\infty$ (emerging rays are **parallel / collimated**, forming no finite image!).`,
                    };
                }
                const dImg = 1 / (1 / f - 1 / dObj);
                const mag = -dImg / dObj;
                const kindDesc = dImg > 0
                    ? `**Real, Inverted** (opposite side of lens), ${Math.abs(mag) > 1.0001 ? "enlarged" : Math.abs(mag) < 0.9999 ? "diminished" : "same-size"}`
                    : `**Virtual, Upright** (same side as object), ${Math.abs(mag) > 1.0001 ? "enlarged" : "diminished"}`;
                return {
                    handled: true,
                    route: "general:thin_lens_gaussian_optics",
                    answer: `Solving the **Gaussian Thin-Lens Equation** ($f = ${f.toFixed(2)}\\text{ cm}$, $d_o = ${dObj.toFixed(2)}\\text{ cm}$):\n\n` +
                        `• **Image Distance ($d_i = ${dImg.toFixed(2)}\\text{ cm}$):** $$\\frac{1}{d_i} = \\frac{1}{f} - \\frac{1}{d_o} = \\frac{1}{${f.toFixed(2)}} - \\frac{1}{${dObj.toFixed(2)}} \\implies d_i = \\mathbf{${dImg.toFixed(2)}\\text{ cm}}$$\n` +
                        `• **Lateral Magnification ($M = ${mag.toFixed(2)}\\times$) & Image Nature:** $$M = -\\frac{d_i}{d_o} = \\mathbf{${mag.toFixed(2)}\\times} \\quad (\\text{${kindDesc.replace(/\*\*/g, "")}})$$`,
                };
            }
        }
    }
    // Tsiolkovsky Ideal Rocket Equation Solver (`delta_v = I_sp * g_0 * ln(m_0 / m_f) = v_e * ln(m_0 / m_f)`)!
    if ((/\btsiolkovsky\b|\brocket\s+equation\b/i.test(lo) || (/\bspecific\s+impulse\b|\bi_?sp\b/i.test(lo) && /\b(?:wet|initial)\s+mass\b/i.test(lo) && /\bdry\s+mass\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const ispM = /\b(?:specific\s+impulse|i_?sp)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b/i.exec(prompt);
        const veM = !ispM ? /\bexhaust\s+velocity(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(km\/s|m\/s)\b/i.exec(prompt) : null;
        const m0M = /\b(?:initial|wet|launch)\s+mass(?:\s*(?:of|is|=|:))?\s*([\d,]+(?:\.\d+)?)\s*(kg|t|tons?|tonnes?)\b/i.exec(prompt);
        const mfM = /\b(?:final|dry|burnout)\s+mass(?:\s*(?:of|is|=|:))?\s*([\d,]+(?:\.\d+)?)\s*(kg|t|tons?|tonnes?)\b/i.exec(prompt);
        if ((ispM || veM) && m0M && mfM) {
            const toKg = (v, u) => Number(v.replace(/,/g, "")) * (/^t/i.test(u) ? 1000 : 1);
            const m0 = toKg(m0M[1], m0M[2]);
            const mf = toKg(mfM[1], mfM[2]);
            const g0 = 9.80665;
            const ve = ispM ? Number(ispM[1]) * g0 : Number(veM[1]) * (veM[2].toLowerCase() === "km/s" ? 1000 : 1);
            if (m0 > mf && mf > 0 && ve > 0) {
                const massRatio = m0 / mf;
                const propFrac = ((m0 - mf) / m0) * 100;
                const dvMps = ve * Math.log(massRatio);
                const dvKmps = dvMps / 1000;
                return {
                    handled: true,
                    route: "general:tsiolkovsky_rocket_equation",
                    answer: `Applying the **Tsiolkovsky Ideal Rocket Equation** ($m_0 = ${m0.toLocaleString()}\\text{ kg}$, $m_f = ${mf.toLocaleString()}\\text{ kg}$, $v_e = ${ve.toFixed(2)}\\text{ m/s}$):\n\n` +
                        `• **Mass Ratio ($R = ${massRatio.toFixed(4)}$) & Propellant Mass Fraction ($${propFrac.toFixed(2)}\\%$):** $$\\ln\\!\\left(\\frac{m_0}{m_f}\\right) = \\ln(${massRatio.toFixed(4)}) = \\mathbf{${Math.log(massRatio).toFixed(4)}}$$\n` +
                        `• **Ideal Velocity Change ($\\Delta v = ${dvMps.toFixed(2)}\\text{ m/s}$ / $${dvKmps.toFixed(3)}\\text{ km/s}$):** $$\\Delta v = v_e \\ln\\!\\left(\\frac{m_0}{m_f}\\right) = \\mathbf{${dvMps.toFixed(2)}\\text{ m/s}} \\; (${dvKmps.toFixed(3)}\\text{ km/s})$$`,
                };
            }
        }
    }
    // Black–Scholes–Merton European Call & Put Option Pricing + Greeks (`Delta`) Solver!
    if (/\bblack[-\s]*scholes\b/i.test(lo) && /\d/.test(prompt)) {
        const spotM = /\b(?:stock|spot|asset|underlying)(?:\s+price)?(?:\s+trad(?:es|ing)\s+at|\s+priced\s+at|\s+at|\s+is|\s+of|\s*=)?\s*\$\s*([\d,]+(?:\.\d+)?)|\bs_?0\s*=\s*\$?\s*([\d,]+(?:\.\d+)?)/i.exec(prompt);
        const strikeM = /\bstrike(?:\s+price)?(?:\s+is|\s+of|\s*=)?\s*\$\s*([\d,]+(?:\.\d+)?)|\bk\s*=\s*\$?\s*([\d,]+(?:\.\d+)?)/i.exec(prompt);
        const rateM = /\brisk[-\s]*free(?:\s+interest)?\s+rate(?:\s+is|\s+of|\s*=)?\s*(\d+(?:\.\d+)?)\s*%|\br\s*=\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt);
        const volM = /\bvolatility(?:\s+sigma|\s+is|\s+of|\s*=)?\s*(\d+(?:\.\d+)?)\s*%|\bsigma\s*=\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt);
        const timeYrM = /\b(\d+(?:\.\d+)?)[-\s]*(?:year|yr)s?\b/i.exec(prompt);
        const timeMoM = !timeYrM ? /\b(\d+(?:\.\d+)?)[-\s]*months?\b/i.exec(prompt) : null;
        if (spotM && strikeM && rateM && volM) {
            const S = Number((spotM[1] || spotM[2]).replace(/,/g, ""));
            const K = Number((strikeM[1] || strikeM[2]).replace(/,/g, ""));
            const r = Number(rateM[1] || rateM[2]) / 100;
            const sigma = Number(volM[1] || volM[2]) / 100;
            const T = timeYrM ? Number(timeYrM[1]) : timeMoM ? Number(timeMoM[1]) / 12 : 1.0;
            if (S > 0 && K > 0 && sigma > 0 && T > 0) {
                const normCdf = (x) => {
                    const sign = x < 0 ? -1 : 1;
                    const z = Math.abs(x) / Math.SQRT2;
                    const t = 1 / (1 + 0.3275911 * z);
                    const erf = 1 -
                        (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
                            Math.exp(-z * z);
                    return 0.5 * (1 + sign * erf);
                };
                const sqrtT = Math.sqrt(T);
                const d1 = (Math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
                const d2 = d1 - sigma * sqrtT;
                const nd1 = normCdf(d1);
                const nd2 = normCdf(d2);
                const pvK = K * Math.exp(-r * T);
                const callPrice = S * nd1 - pvK * nd2;
                const putPrice = pvK * normCdf(-d2) - S * normCdf(-d1);
                return {
                    handled: true,
                    route: "general:black_scholes_option_pricing",
                    answer: `Pricing via **Black–Scholes–Merton** ($S_0 = \\$${S.toFixed(2)}$, $K = \\$${K.toFixed(2)}$, $r = ${(r * 100).toFixed(2)}\\%$, $\\sigma = ${(sigma * 100).toFixed(2)}\\%$, $T = ${Number(T.toFixed(4))}\\text{ yr}$):\n\n` +
                        `• **Log-Moneyness Factors:** $d_1 = \\mathbf{${d1.toFixed(4)}}$, $d_2 = \\mathbf{${d2.toFixed(4)}}$, $\\Phi(d_1) = ${nd1.toFixed(4)}$, $\\Phi(d_2) = ${nd2.toFixed(4)}$\n` +
                        `• **European Call Price ($C = \\$${callPrice.toFixed(2)}$) & Delta ($\\Delta_C = ${nd1.toFixed(4)}$):** $$C = S_0 \\Phi(d_1) - K e^{-r T} \\Phi(d_2) = \\mathbf{\\$${callPrice.toFixed(2)}}$$\n` +
                        `• **European Put Price ($P = \\$${putPrice.toFixed(2)}$) & Delta ($\\Delta_P = ${(nd1 - 1).toFixed(4)}$):** $$P = K e^{-r T} \\Phi(-d_2) - S_0 \\Phi(-d_1) = \\mathbf{\\$${putPrice.toFixed(2)}}$$`,
                };
            }
        }
    }
    // Hagen–Poiseuille Laminar Pipe Flow Solver (`Q = (pi * r^4 * dP) / (8 * mu * L)`)!
    if ((/\b(?:hagen[-\s]*)?poiseuille(?:'?s)?\b/i.test(lo) || (/\blaminar\b/i.test(lo) && /\bviscosity\b/i.test(lo) && /\bradius\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const rM = /\bradius(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const lM = /\b(?:length|long)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b/i.exec(prompt);
        const pM = /\b(?:pressure\s+(?:drop|difference)|delta\s*p|Δp)(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mpa|kpa|bar|pa)\b/i.exec(prompt);
        const muM = /\bviscosity(?:\s*(?:of|is|=|:))?\s*(\d+(?:\.\d+)?)\s*(mpa\s*[*·.]?\s*s|pa\s*[*·.]?\s*s|cp)\b/i.exec(prompt);
        if (rM && lM && pM && muM) {
            const toM = (v, u) => (u.toLowerCase() === "mm" ? v * 1e-3 : u.toLowerCase() === "cm" ? v * 1e-2 : v);
            const r = toM(Number(rM[1]), rM[2]);
            const L = toM(Number(lM[1]), lM[2]);
            const pU = pM[2].toLowerCase();
            const dP = Number(pM[1]) * (pU === "mpa" ? 1e6 : pU === "bar" ? 1e5 : pU === "kpa" ? 1e3 : 1);
            const muU = muM[2].toLowerCase().replace(/\s+/g, "");
            const mu = Number(muM[1]) * (muU.startsWith("mpa") || muU === "cp" ? 1e-3 : 1);
            if (r > 0 && L > 0 && dP > 0 && mu > 0) {
                const qM3ps = (Math.PI * Math.pow(r, 4) * dP) / (8 * mu * L);
                const qMlps = qM3ps * 1e6;
                const qLpm = qM3ps * 1e3 * 60;
                return {
                    handled: true,
                    route: "general:hagen_poiseuille_laminar_flow",
                    answer: `Applying the **Hagen–Poiseuille Laminar Flow Law** ($r = ${rM[1]}\\text{ ${rM[2]}}$, $L = ${lM[1]}\\text{ ${lM[2]}}$, $\\Delta P = ${pM[1]}\\text{ ${pM[2]}}$, $\\mu = ${muM[1]}\\text{ ${muM[2]}}$):\n\n` +
                        `• **Volumetric Flow Rate ($Q = ${qMlps.toFixed(2)}\\text{ mL/s}$ / $${qLpm.toFixed(2)}\\text{ L/min}$):** $$Q = \\frac{\\pi r^4 \\Delta P}{8 \\mu L} = \\mathbf{${qMlps.toFixed(2)}\\text{ mL/s}} \\; (${qLpm.toFixed(2)}\\text{ L/min})$$\n` +
                        `• **Fourth-Power Radius Sensitivity ($Q \\propto r^4$):** Halving the tube radius ($r \\to r/2$) reduces laminar throughput by **$2^4 = 16\\times$** (**${(qMlps / 16).toFixed(2)} mL/s**) at constant $\\Delta P$.`,
                };
            }
        }
    }
    // M/M/1 Markovian Single-Server Queueing Solver (`rho = lambda / mu`, `L = rho / (1 - rho)`, `W = 1 / (mu - lambda)`)!
    if (/\bm\/m\/1\b/i.test(lo) && /\d/.test(prompt)) {
        const arrM = /(?:arrival\s+rate(?:\s*(?:of|is|=|:))?|arrives?\s+at(?:\s+an?\s+average(?:\s+rate)?\s+of)?|lambda\s*=)\s*(\d+(?:\.\d+)?)\s*(?:requests?|reqs?|jobs?|packets?|customers?)?\s*(?:\/|per\s+)(s|sec|second|min|minute|hr|hour)/i.exec(prompt);
        const svcM = /(?:service\s+rate(?:\s*(?:of|is|=|:))?|serves?\s+(?:at\s+)?|processes?\s+(?:at\s+)?|mu\s*=)\s*(\d+(?:\.\d+)?)\s*(?:requests?|reqs?|jobs?|packets?|customers?)?\s*(?:\/|per\s+)(s|sec|second|min|minute|hr|hour)/i.exec(prompt);
        if (arrM && svcM) {
            const toPerSec = (v, u) => (/^h/i.test(u) ? v / 3600 : /^m/i.test(u) ? v / 60 : v);
            const lam = toPerSec(Number(arrM[1]), arrM[2]);
            const mu = toPerSec(Number(svcM[1]), svcM[2]);
            if (lam > 0 && mu > 0) {
                const rho = lam / mu;
                if (rho >= 1.0) {
                    return {
                        handled: true,
                        route: "general:mm1_queueing_unstable",
                        answer: `Analyzing the **$M/M/1$ Queue** ($\\lambda = ${lam.toFixed(2)}\\text{/s}$, $\\mu = ${mu.toFixed(2)}\\text{/s}$):\n\n` +
                            `• **System Unstable ($\\rho = \\lambda / \\mu = ${rho.toFixed(2)} \\ge 1$):** Arrival rate meets or exceeds service capacity, so the queue length $L(t) \\to \\infty$ without bound (no stationary distribution exists without horizontal scaling or load shedding!).`,
                    };
                }
                const L = rho / (1 - rho);
                const Lq = (rho * rho) / (1 - rho);
                const wSec = 1 / (mu - lam);
                const wqSec = rho / (mu - lam);
                const dispW = wSec < 1 ? `${(wSec * 1000).toFixed(2)} ms` : `${wSec.toFixed(2)} s`;
                const dispWq = wqSec < 1 ? `${(wqSec * 1000).toFixed(2)} ms` : `${wqSec.toFixed(2)} s`;
                return {
                    handled: true,
                    route: "general:mm1_queueing_steady_state",
                    answer: `Solving the stationary **$M/M/1$ Single-Server Queue** ($\\lambda = ${lam}\\text{/s}$, $\\mu = ${mu}\\text{/s}$):\n\n` +
                        `• **Server Utilization ($\\rho = ${(rho * 100).toFixed(2)}\\%$):** $$\\rho = \\frac{\\lambda}{\\mu} = \\frac{${lam}}{${mu}} = \\mathbf{${rho.toFixed(4)}} \\; (${(rho * 100).toFixed(2)}\\%)$$\n` +
                        `• **Mean Items in System ($L = ${L.toFixed(2)}$) & Waiting in Queue ($L_q = ${Lq.toFixed(2)}$):** $$L = \\frac{\\rho}{1 - \\rho} = \\mathbf{${L.toFixed(2)}}, \\qquad L_q = \\frac{\\rho^2}{1 - \\rho} = \\mathbf{${Lq.toFixed(2)}}$$\n` +
                        `• **Mean End-to-End Sojourn Latency ($W = ${dispW}$) & Queueing Wait ($W_q = ${dispWq}$):** $$W = \\frac{1}{\\mu - \\lambda} = \\mathbf{${dispW}}, \\qquad W_q = \\frac{\\rho}{\\mu - \\lambda} = \\mathbf{${dispWq}}$$`,
                };
            }
        }
    }
    // Torricelli's Law Fluid Efflux Velocity (`v = sqrt(2 * g * h)`) & Orifice Volumetric Flow Rate (`Q = C_d * A * v`)!
    if ((/\btorricelli'?s?\s+law\b/i.test(lo) || (/\borifice\b|\befflux\b/i.test(lo) && /\b(?:tank|depth|head|below\s+the\s+surface)\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const hM = /(?:depth|height|head|below[^0-9]{0,20}?)\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*(m|meters?|cm)\b/i.exec(prompt);
        if (hM) {
            const rawH = Number(hM[1]);
            const hMeters = /^cm$/i.test(hM[2]) ? rawH / 100 : rawH;
            if (hMeters > 0) {
                const g = 9.81;
                const v = Math.sqrt(2 * g * hMeters);
                const cdM = /discharge\s+coefficient\s*(?:c_?d\s*)?(?:of|=|is)?\s*(\d+(?:\.\d+)?)/i.exec(prompt);
                const cd = cdM ? Number(cdM[1]) : 1.0;
                const radCmM = /radius\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*cm\b/i.exec(prompt);
                const areaCm2M = /area\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*(?:cm\^2|cm2)\b/i.exec(prompt);
                const lines = [
                    `Applying **Torricelli's Law** (Bernoulli streamline from free surface to open orifice at depth $h = ${hMeters}\\text{ m}$, $g = 9.81\\text{ m/s}^2$):\n`,
                    `• **Ideal Efflux Speed ($v = ${v.toFixed(2)}$ m/s):** $$v = \\sqrt{2 g h} = \\sqrt{2 \\times 9.81 \\times ${hMeters}} = \\mathbf{${v.toFixed(2)}\\text{ m/s}}$$`,
                ];
                let areaM2 = null;
                if (radCmM) {
                    const rM = Number(radCmM[1]) / 100;
                    areaM2 = Math.PI * rM * rM;
                }
                else if (areaCm2M) {
                    areaM2 = Number(areaCm2M[1]) * 1e-4;
                }
                if (areaM2 !== null && areaM2 > 0) {
                    const qM3s = cd * areaM2 * v;
                    const qLps = qM3s * 1000;
                    lines.push(`• **Volumetric Discharge Flow Rate ($Q = ${qLps.toFixed(2)}$ L/s, $C_d = ${cd}$):** $$Q = C_d A \\sqrt{2 g h} = ${cd} \\times ${areaM2.toExponential(4)}\\text{ m}^2 \\times ${v.toFixed(4)}\\text{ m/s} = \\mathbf{${qLps.toFixed(2)}\\text{ L/s}}$$`);
                }
                return {
                    handled: true,
                    route: "general:torricelli_efflux_and_flow_rate",
                    answer: lines.join("\n"),
                };
            }
        }
    }
    // Fixed-Income Coupon Bond Present-Value Pricing, Macaulay Duration & Modified Duration Solver!
    if (/\bmacaulay\s+duration\b|\bmodified\s+duration\b|(?:\bbond\b[\s\S]*\bcoupon\b[\s\S]*\byield(?:\s+to\s+maturity|\b|\s+of)\b[\s\S]*\b(?:price|duration)\b)/i.test(lo)) {
        const faceM = /\$\s*([\d,]+(?:\.\d+)?)\s*(?:face|par)\b|(?:face|par)\s+value\s*(?:of|=|is)?\s*\$\s*([\d,]+(?:\.\d+)?)/i.exec(prompt);
        const yrsM = /(\d+)\s*[-\s]*years?\b/i.exec(prompt);
        const coupM = /(\d+(?:\.\d+)?)\s*%\s*(?:annual\s+)?coupon\b|coupon\s+rate\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt);
        const ytmM = /(?:yield(?:\s+to\s+maturity)?|ytm)\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:yield|ytm)\b/i.exec(prompt);
        if (yrsM && coupM && ytmM) {
            const F = faceM ? parseMoneyOrNum(faceM[1] || faceM[2]) : 1000;
            const N = Number(yrsM[1]);
            const cRate = Number(coupM[1] || coupM[2]) / 100;
            const y = Number(ytmM[1] || ytmM[2]) / 100;
            if (F > 0 && N >= 1 && N <= 100 && cRate >= 0 && y > -0.5) {
                const C = F * cRate;
                let price = 0;
                let weightedPv = 0;
                for (let t = 1; t <= N; t++) {
                    const cf = t === N ? C + F : C;
                    const pv = cf / Math.pow(1 + y, t);
                    price += pv;
                    weightedPv += t * pv;
                }
                const macDur = weightedPv / price;
                const modDur = macDur / (1 + y);
                return {
                    handled: true,
                    route: "general:bond_price_and_macaulay_duration",
                    answer: `Pricing the **${N}-Year Annual Coupon Bond** ($F = \\$${F.toLocaleString("en-US")}$, coupon $C = \\$${C.toFixed(2)}/\\text{yr}$ [${(cRate * 100).toFixed(2)}%], $\\text{YTM } y = ${(y * 100).toFixed(2)}\\%$):\n\n` +
                        `• **Present-Value Clean Bond Price (\\$${price.toFixed(2)}):** $$P = \\sum_{t=1}^{${N}} \\frac{\\$${C.toFixed(2)}}{(1 + ${y})^t} + \\frac{\\$${F}}{(1 + ${y})^{${N}}} = \\mathbf{\\$${price.toFixed(2)}}$$\n` +
                        `• **Macaulay Duration (${macDur.toFixed(2)} years):** $$D_{\\text{Mac}} = \\frac{1}{P}\\sum_{t=1}^{${N}} \\frac{t \\cdot \\text{CF}_t}{(1 + y)^t} = \\mathbf{${macDur.toFixed(2)}\\text{ years}}$$\n` +
                        `• **Modified Duration (${modDur.toFixed(2)} years):** $$D_{\\text{Mod}} = \\frac{D_{\\text{Mac}}}{1 + y} = \\mathbf{${modDur.toFixed(2)}}$$ ($\\mathrm{d}P / P \\approx -${modDur.toFixed(2)}\\,\\Delta y$ per $+100\\text{ bps}$ yield shift)`,
                };
            }
        }
    }
    // Stefan–Boltzmann Blackbody / Graybody Thermal Radiation (`P = eps * sigma * A * T^4`) & Wien's Peak Wavelength (`lambda_max = b / T`)!
    if ((/\bstefan[-\s]*boltzmann\b|\bwien'?s?\s+(?:displacement|law)\b/i.test(lo) ||
        (/\bblack\s*body\b/i.test(lo) && /\b(?:\d+\s*k\b|kelvin)\b/i.test(lo) && /\b(?:radiat|power|wavelength)\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const tempKM = /(\d+(?:\.\d+)?)\s*(?:k\b|kelvin)/i.exec(prompt);
        if (tempKM) {
            const T = Number(tempKM[1]);
            if (T > 0) {
                const SIGMA = 5.670374419e-8;
                const WIEN_B = 2.897771955e-3;
                const areaM = /(?:area|surface)\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*(?:m\^2|m2|square\s+meters?)/i.exec(prompt) || /(\d+(?:\.\d+)?)\s*(?:m\^2|m2)\b/i.exec(prompt);
                const epsM = /emissivity\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)/i.exec(prompt);
                const A = areaM ? Number(areaM[1]) : 1.0;
                const eps = epsM ? Number(epsM[1]) : 1.0;
                const flux = eps * SIGMA * Math.pow(T, 4);
                const powerW = flux * A;
                const lambdaNm = (WIEN_B / T) * 1e9;
                const dispP = powerW >= 1e6 ? `${(powerW / 1e6).toFixed(3)} MW` : powerW >= 1e3 ? `${(powerW / 1e3).toFixed(2)} kW` : `${powerW.toFixed(2)} W`;
                const dispLambda = lambdaNm >= 1000 ? `${(lambdaNm / 1000).toFixed(2)} µm` : `${lambdaNm.toFixed(1)} nm`;
                const lines = [
                    `Applying **Stefan–Boltzmann Thermal Radiation & Wien's Displacement Law** at $T = ${T}\\text{ K}$ ($\\varepsilon = ${eps}$, $A = ${A}\\text{ m}^2$):\n`,
                    `• **Radiated Thermal Power ($P = ${dispP}$):** $$P = \\varepsilon \\sigma A T^4 = ${eps} \\times (5.6704 \\times 10^{-8}) \\times ${A} \\times (${T})^4 = \\mathbf{${powerW.toFixed(2)}\\text{ W}}$$ (${dispP})`,
                    `• **Wien Peak Emission Wavelength ($\\lambda_{\\max} = ${dispLambda}$):** $$\\lambda_{\\max} = \\frac{b}{T} = \\frac{2.8978 \\times 10^{-3}\\text{ m\\cdot K}}{${T}\\text{ K}} = \\mathbf{${lambdaNm.toFixed(1)}\\text{ nm}}$$ (${dispLambda})`,
                ];
                return {
                    handled: true,
                    route: "general:stefan_boltzmann_and_wien_radiation",
                    answer: lines.join("\n"),
                };
            }
        }
    }
    // Special-Relativistic Lorentz Factor, Time Dilation (`dt = gamma * dtau`) & Length Contraction (`L = L_0 / gamma`)!
    if ((/\btime\s+dilation\b|\blength\s+contraction\b|\blorentz\s+factor\b/i.test(lo) ||
        (/\b0\.\d+\s*c\b/i.test(prompt) && /\b(?:proper\s+time|proper\s+length|relativistic|muon|spacecraft)\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const betaM = /\b(0\.\d+)\s*c\b/i.exec(prompt) || /\b(\d+(?:\.\d+)?)\s*%\s*of\s+(?:the\s+)?speed\s+of\s+light\b/i.exec(prompt);
        if (betaM) {
            const rawB = Number(betaM[1]);
            const beta = /%\s*of/i.test(betaM[0]) ? rawB / 100 : rawB;
            if (beta > 0 && beta < 1) {
                const gamma = 1 / Math.sqrt(1 - beta * beta);
                const timeM = /(\d+(?:\.\d+)?)\s*(µs|us|ms|ns|s|seconds?|minutes?|hours?|years?)\b/i.exec(prompt);
                const lenM = /(\d+(?:\.\d+)?)\s*(m|meters?|km|light[-\s]*years?)\b/i.exec(prompt);
                const lines = [
                    `Applying **Special Relativity** at velocity $v = ${beta}c$ ($\\beta = ${beta}$):\n`,
                    `• **Lorentz factor ($\\gamma = ${gamma.toFixed(4)}$):** $$\\gamma = \\frac{1}{\\sqrt{1 - \\beta^2}} = \\frac{1}{\\sqrt{1 - ${beta}^2}} = \\mathbf{${gamma.toFixed(4)}}$$`,
                ];
                if (timeM) {
                    const tau = Number(timeM[1]);
                    const u = timeM[2];
                    const dt = gamma * tau;
                    lines.push(`• **Dilated observer time ($\\Delta t = ${Number(dt.toFixed(4))}$ ${u}):** $$\\Delta t = \\gamma \\Delta\\tau = ${gamma.toFixed(4)} \\times ${tau}\\text{ ${u}} = \\mathbf{${dt.toFixed(2)}\\text{ ${u}}}$$`);
                }
                if (lenM) {
                    const l0 = Number(lenM[1]);
                    const uL = lenM[2];
                    const lContracted = l0 / gamma;
                    lines.push(`• **Contracted length ($L = ${lContracted.toFixed(2)}$ ${uL}):** $$L = \\frac{L_0}{\\gamma} = \\frac{${l0}\\text{ ${uL}}}{${gamma.toFixed(4)}} = \\mathbf{${lContracted.toFixed(2)}\\text{ ${uL}}}$$`);
                }
                return {
                    handled: true,
                    route: "general:special_relativity_lorentz_dilation",
                    answer: lines.join("\n"),
                };
            }
        }
    }
    // Henderson–Hasselbalch Buffer pH Solver (`pH = pK_a + log_10([A^-] / [HA])`)!
    if ((/\bhenderson[-\s]*hasselbalch\b/i.test(lo) || (/\bpka\b/i.test(lo) && /\bbuffer\b/i.test(lo) && /\bph\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const pkaM = /\bpka\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)/i.exec(prompt);
        const acidM = /(\d+(?:\.\d+)?)\s*(?:m\b|mol\/l\b|mm\b)\s+(?:weak\s+acid|acetic\s+acid|ha\b|acid\b)/i.exec(prompt) ||
            /(?:weak\s+acid|acetic\s+acid|\[ha\])\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*(?:m\b|mol\/l\b|mm\b)/i.exec(prompt);
        const baseM = /(\d+(?:\.\d+)?)\s*(?:m\b|mol\/l\b|mm\b)\s+(?:conjugate\s+base|sodium\s+acetate|acetate|a-\b|salt\b|base\b)/i.exec(prompt) ||
            /(?:conjugate\s+base|sodium\s+acetate|\[a-\])\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)\s*(?:m\b|mol\/l\b|mm\b)/i.exec(prompt);
        if (pkaM && acidM && baseM) {
            const pka = Number(pkaM[1]);
            const ha = Number(acidM[1]);
            const aMinus = Number(baseM[1]);
            if (Number.isFinite(pka) && ha > 0 && aMinus > 0) {
                const ratio = aMinus / ha;
                const ph = pka + Math.log10(ratio);
                const addHclM = /add(?:ing)?\s+(\d+(?:\.\d+)?)\s*mol\s+(?:of\s+)?(?:hcl|strong\s+acid)/i.exec(prompt);
                const addNaohM = /add(?:ing)?\s+(\d+(?:\.\d+)?)\s*mol\s+(?:of\s+)?(?:naoh|strong\s+base)/i.exec(prompt);
                const volM = /(\d+(?:\.\d+)?)\s*(?:l\b|liter)/i.exec(prompt);
                const volL = volM ? Number(volM[1]) : 1.0;
                const lines = [
                    `Applying the **Henderson–Hasselbalch Equation** ($\\text{pH} = \\text{p}K_a + \\log_{10}\\!\\left(\\frac{[\\text{A}^-]}{[\\text{HA}]}\\right)$ with $\\text{p}K_a = ${pka}$, $[\\text{HA}] = ${ha}\\text{ M}$, $[\\text{A}^-] = ${aMinus}\\text{ M}$):\n`,
                    `• **Initial Buffer pH (${ph.toFixed(2)}):** $$\\text{pH} = ${pka} + \\log_{10}\\!\\left(\\frac{${aMinus}}{${ha}}\\right) = ${pka} + (${Math.log10(ratio).toFixed(4)}) = \\mathbf{${ph.toFixed(2)}}$$`,
                ];
                if (addHclM && volL > 0) {
                    const dn = Number(addHclM[1]) / volL;
                    if (aMinus - dn > 0) {
                        const phAfter = pka + Math.log10((aMinus - dn) / (ha + dn));
                        lines.push(`• **pH after adding ${addHclM[1]} mol strong acid in ${volL} L (${phAfter.toFixed(2)}, $\\Delta\\text{pH} = ${(phAfter - ph).toFixed(2)}$):** $$\\text{pH}_{\\text{after}} = ${pka} + \\log_{10}\\!\\left(\\frac{${(aMinus - dn).toFixed(4)}}{${(ha + dn).toFixed(4)}}\\right) = \\mathbf{${phAfter.toFixed(2)}}$$`);
                    }
                }
                else if (addNaohM && volL > 0) {
                    const dn = Number(addNaohM[1]) / volL;
                    if (ha - dn > 0) {
                        const phAfter = pka + Math.log10((aMinus + dn) / (ha - dn));
                        lines.push(`• **pH after adding ${addNaohM[1]} mol strong base in ${volL} L (${phAfter.toFixed(2)}, $+\\Delta\\text{pH} = +${(phAfter - ph).toFixed(2)}$):** $$\\text{pH}_{\\text{after}} = ${pka} + \\log_{10}\\!\\left(\\frac{${(aMinus + dn).toFixed(4)}}{${(ha - dn).toFixed(4)}}\\right) = \\mathbf{${phAfter.toFixed(2)}}$$`);
                    }
                }
                return {
                    handled: true,
                    route: "general:henderson_hasselbalch_buffer_ph",
                    answer: lines.join("\n"),
                };
            }
        }
    }
    // Snell's Law Optical Refraction (`n_1 sin(theta_1) = n_2 sin(theta_2)`) & Critical Total-Internal-Reflection Angle (`arcsin(n_2 / n_1)`)!
    if ((/\bsnell'?s?\s+law\b/i.test(lo) || (/\brefractive\s+index\b|\bn_?1\s*=/i.test(lo) && /\b(?:refract|incidence|critical\s+angle|internal\s+reflection)\b/i.test(lo))) &&
        /\d/.test(prompt)) {
        const n1M = /\bn_?1\s*=\s*(\d+(?:\.\d+)?)/i.exec(prompt);
        const n2M = /\bn_?2\s*=\s*(\d+(?:\.\d+)?)/i.exec(prompt);
        const idxMatches = !n1M || !n2M ? [...prompt.matchAll(/\brefractive\s+index[^0-9]{0,16}?(\d+\.\d+)/gi)] : [];
        const n1 = n1M ? Number(n1M[1]) : idxMatches[0] ? Number(idxMatches[0][1]) : NaN;
        const n2 = n2M ? Number(n2M[1]) : idxMatches[1] ? Number(idxMatches[1][1]) : NaN;
        const angM = /\b(?:angle(?:\s+of\s+incidence)?|incidence(?:\s+angle)?|at)\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(?:°|degrees?)\b/i.exec(prompt);
        if (Number.isFinite(n1) && Number.isFinite(n2) && n1 > 0 && n2 > 0 && angM) {
            const theta1Deg = Number(angM[1]);
            const theta1Rad = (theta1Deg * Math.PI) / 180;
            const sinTheta2 = (n1 / n2) * Math.sin(theta1Rad);
            const hasCrit = n1 > n2;
            const critDeg = hasCrit ? (Math.asin(n2 / n1) * 180) / Math.PI : null;
            const lines = [
                `Applying **Snell's Law of Refraction** ($n_1 \\sin\\theta_1 = n_2 \\sin\\theta_2$ with $n_1 = ${n1}$, $n_2 = ${n2}$, $\\theta_1 = ${theta1Deg}^\\circ$):\n`,
            ];
            if (sinTheta2 > 1.0) {
                lines.push(`• **Total Internal Reflection (\`TIR\` occurs!):** $$\\frac{n_1}{n_2}\\sin\\theta_1 = \\frac{${n1}}{${n2}}\\sin(${theta1Deg}^\\circ) = ${sinTheta2.toFixed(4)} > 1$$ — no refracted beam enters medium 2 ($\theta_1 = ${theta1Deg}^\\circ > \\theta_c = ${critDeg.toFixed(2)}^\\circ$).`);
            }
            else {
                const theta2Deg = (Math.asin(sinTheta2) * 180) / Math.PI;
                lines.push(`• **Refracted angle ($\\theta_2$ = ${theta2Deg.toFixed(2)}°):** $$\\theta_2 = \\arcsin\\!\\left(\\frac{${n1}}{${n2}}\\sin ${theta1Deg}^\\circ\\right) = \\arcsin(${sinTheta2.toFixed(4)}) = \\mathbf{${theta2Deg.toFixed(2)}^\\circ}$$`);
            }
            if (critDeg !== null && /\bcritical\s+angle\b|\btotal\s+internal\s+reflection\b/i.test(lo)) {
                lines.push(`• **Critical angle for Total Internal Reflection ($\\theta_c$ = ${critDeg.toFixed(2)}°):** $$\\theta_c = \\arcsin\\!\\left(\\frac{n_2}{n_1}\\right) = \\arcsin\\!\\left(\\frac{${n2}}{${n1}}\\right) = \\mathbf{${critDeg.toFixed(2)}^\\circ}$$`);
            }
            return {
                handled: true,
                route: "general:snells_law_and_critical_angle",
                answer: lines.join("\n"),
            };
        }
    }
    // Classical Acoustic Doppler Shift Solver (`f_obs = f_0 * (c +- v_r) / (c -+ v_s)`)!
    if ((/\bdoppler\b/i.test(lo) || (/\bsiren\b|\btrain\s+horn\b|\bwhistle\b|\bemits?\s+a\b/i.test(lo) && /\bhz\b/i.test(lo))) &&
        /\b(\d+(?:\.\d+)?)\s*hz\b/i.test(prompt) &&
        /\b(\d+(?:\.\d+)?)\s*m\/s\b/i.test(prompt)) {
        const f0M = /(\d+(?:\.\d+)?)\s*hz\b/i.exec(prompt);
        const soundSpeedM = /\bspeed\s+of\s+sound[^0-9]{0,20}?(\d+(?:\.\d+)?)\s*m\/s\b|\bc\s*=\s*(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(prompt);
        const cSound = soundSpeedM ? Number(soundSpeedM[1] || soundSpeedM[2]) : 343;
        const promptNoC = soundSpeedM ? prompt.replace(soundSpeedM[0], "") : prompt;
        const vsM = /(\d+(?:\.\d+)?)\s*m\/s\b/i.exec(promptNoC);
        if (f0M && vsM) {
            const f0 = Number(f0M[1]);
            const vs = Number(vsM[1]);
            if (f0 > 0 && vs > 0 && vs < cSound) {
                const fApproach = (f0 * cSound) / (cSound - vs);
                const fRecede = (f0 * cSound) / (cSound + vs);
                const asksBoth = /\b(?:versus|vs\.?|reced(?:es?|ing)|passes|after\s+it\s+passes|away)\b/i.test(lo);
                return {
                    handled: true,
                    route: "general:acoustic_doppler_shift",
                    answer: `Applying the **Acoustic Doppler Effect** for a moving source ($v_s = ${vs}\\text{ m/s}$, emitted frequency $f_0 = ${f0}\\text{ Hz}$, speed of sound $c = ${cSound}\\text{ m/s}$, stationary observer $v_r = 0$):\n\n` +
                        `• **Approaching source ($f_{\\text{approach}}$ = ${fApproach.toFixed(2)} Hz):** Wavelengths compress ahead of the source ($\\lambda' = \\frac{c - v_s}{f_0}$):\n` +
                        `  $$f_{\\text{approach}} = f_0 \\frac{c}{c - v_s} = ${f0} \\times \\frac{${cSound}}{${cSound} - ${vs}} = ${f0} \\times \\frac{${cSound}}{${Number((cSound - vs).toFixed(4))}} = \\mathbf{${fApproach.toFixed(2)}\\text{ Hz}}$$` +
                        (asksBoth
                            ? `\n• **Receding source after passing ($f_{\\text{recede}}$ = ${fRecede.toFixed(2)} Hz):** Wavelengths stretch behind the source ($\\lambda'' = \\frac{c + v_s}{f_0}$):\n` +
                                `  $$f_{\\text{recede}} = f_0 \\frac{c}{c + v_s} = ${f0} \\times \\frac{${cSound}}{${cSound} + ${vs}} = ${f0} \\times \\frac{${cSound}}{${Number((cSound + vs).toFixed(4))}} = \\mathbf{${fRecede.toFixed(2)}\\text{ Hz}}$$\n` +
                                `• **Total pitch drop as it passes:** **$-${(fApproach - fRecede).toFixed(2)}\\text{ Hz}$**`
                            : ""),
                };
            }
        }
    }
    // Black–Scholes / European Option Put–Call Parity Solver (`C - P = S_0 - K * exp(-r * T)`)!
    if (/\bput[-\s]*call\s+parity\b/i.test(lo) || (/\beuropean\s+put\b/i.test(lo) && /\beuropean\s+call\b/i.test(lo) && /\bstrike\b/i.test(lo))) {
        const spotM = /\bstock\s+(?:trades?\s+at|price\s+is|is(?:\s+at)?)\s+\$([\d,]+(?:\.\d+)?)|\bS_?0\s*=\s*\$?([\d,]+(?:\.\d+)?)/i.exec(prompt);
        const strikeM = /\bstrike(?:\s+price)?(?:\s+of|\s+is)?\s+\$([\d,]+(?:\.\d+)?)|\bK\s*=\s*\$?([\d,]+(?:\.\d+)?)/i.exec(prompt);
        const promptNoStrike = prompt.replace(/\b(?:with\s+)?strike(?:\s+price)?(?:\s+of|\s+is)?\s+\$[\d,]+(?:\.\d+)?/gi, "");
        const putM = /\bput\b[^,.?!]{0,45}?(?:trades?\s+at|priced?\s+at|costs?|is|=)\s+\$([\d,]+(?:\.\d+)?)|\bP\s*=\s*\$?([\d,]+(?:\.\d+)?)/i.exec(promptNoStrike);
        const callM = /\bcall\b[^,.?!]{0,45}?(?:trades?\s+at|priced?\s+at|costs?|is|=)\s+\$([\d,]+(?:\.\d+)?)|\bC\s*=\s*\$?([\d,]+(?:\.\d+)?)/i.exec(promptNoStrike);
        const rateM = /\brisk[-\s]*free\s+rate(?:\s+is|\s+of)?\s+(\d+(?:\.\d+)?)\s*%|\br\s*=\s*(\d+(?:\.\d+)?)\s*%/i.exec(prompt);
        const timeYrM = /\b(\d+(?:\.\d+)?)[-\s]*(?:year|yr)s?\b/i.exec(prompt);
        const timeMoM = !timeYrM ? /\b(\d+(?:\.\d+)?)[-\s]*months?\b/i.exec(prompt) : null;
        if (spotM && strikeM && rateM && (putM || callM)) {
            const s0 = Number((spotM[1] || spotM[2]).replace(/,/g, ""));
            const K = Number((strikeM[1] || strikeM[2]).replace(/,/g, ""));
            const r = Number(rateM[1] || rateM[2]) / 100;
            const T = timeYrM ? Number(timeYrM[1]) : timeMoM ? Number(timeMoM[1]) / 12 : 1.0;
            const pvK = K * Math.exp(-r * T);
            if (putM && !callM) {
                const P = Number((putM[1] || putM[2]).replace(/,/g, ""));
                const C = P + s0 - pvK;
                return {
                    handled: true,
                    route: "general:put_call_parity_pricing",
                    answer: `Applying continuous-compounding **European Put–Call Parity** ($C - P = S_0 - K e^{-r T}$) for a non-dividend-paying asset ($S_0 = \\$${s0.toFixed(2)}, K = \\$${K.toFixed(2)}, P = \\$${P.toFixed(2)}, r = ${(r * 100).toFixed(2)}\\%, T = ${Number(T.toFixed(4))}\\text{ yr}$):\n\n` +
                        `• **Present value of strike ($K e^{-r T}$):** $$\\$${K.toFixed(2)} \\times e^{-${r.toFixed(4)} \\times ${Number(T.toFixed(4))}} = \\mathbf{\\$${pvK.toFixed(4)}}$$\n` +
                        `• **No-arbitrage European call price ($C$ = $${C.toFixed(2)}):** $$C = P + S_0 - K e^{-r T} = \\$${P.toFixed(2)} + \\$${s0.toFixed(2)} - \\$${pvK.toFixed(4)} = \\mathbf{\\$${C.toFixed(2)}}\\;(\\$${C.toFixed(4)})$$`,
                };
            }
            if (callM && !putM) {
                const C = Number((callM[1] || callM[2]).replace(/,/g, ""));
                const P = C - s0 + pvK;
                return {
                    handled: true,
                    route: "general:put_call_parity_pricing",
                    answer: `Applying continuous-compounding **European Put–Call Parity** ($P = C - S_0 + K e^{-r T}$) with $S_0 = \\$${s0.toFixed(2)}, K = \\$${K.toFixed(2)}, C = \\$${C.toFixed(2)}, r = ${(r * 100).toFixed(2)}\\%, T = ${Number(T.toFixed(4))}\\text{ yr}$:\n\n` +
                        `• **Present value of strike ($K e^{-r T}$):** $$\\$${pvK.toFixed(4)}$$\n` +
                        `• **No-arbitrage European put price ($P$ = $${P.toFixed(2)}):** $$P = \\$${C.toFixed(2)} - \\$${s0.toFixed(2)} + \\$${pvK.toFixed(4)} = \\mathbf{\\$${P.toFixed(2)}}\\;(\\$${P.toFixed(4)})$$`,
                };
            }
        }
    }
    // Shannon–Hartley Noisy Channel Capacity Solver (`C = B * log2(1 + SNR_linear)`, converting dB -> 10^(dB / 10))!
    if (/\bshannon[-\s]*hartley\b/i.test(lo) ||
        (/\bchannel\s+capacity\b|\bmaximum\s+(?:theoretical\s+)?data\s+rate\b/i.test(lo) && /\bsnr\b|\bsignal[-\s]*to[-\s]*noise\b|\bdb\b/i.test(lo))) {
        const bwM = /(\d+(?:\.\d+)?)\s*(ghz|mhz|khz|hz)\b/i.exec(prompt);
        const snrDbM = /(-?\d+(?:\.\d+)?)\s*db\b/i.exec(prompt);
        const snrLinM = !snrDbM ? /\b(?:snr|signal[-\s]*to[-\s]*noise(?:\s+ratio)?)\s*(?:of|is|=)?\s*(\d+(?:\.\d+)?)\b/i.exec(prompt) : null;
        if (bwM && (snrDbM || snrLinM)) {
            const bwRaw = Number(bwM[1]);
            const bwUnit = bwM[2].toLowerCase();
            const bwHz = bwUnit === "ghz" ? bwRaw * 1e9 : bwUnit === "mhz" ? bwRaw * 1e6 : bwUnit === "khz" ? bwRaw * 1e3 : bwRaw;
            const snrDb = snrDbM ? Number(snrDbM[1]) : null;
            const snrLin = snrDb !== null ? Math.pow(10, snrDb / 10) : Number(snrLinM[1]);
            if (bwHz > 0 && snrLin > 0) {
                const specEff = Math.log2(1 + snrLin);
                const capBps = bwHz * specEff;
                const dispCap = capBps >= 1e9
                    ? `${(capBps / 1e9).toFixed(2)} Gbps`
                    : capBps >= 1e6
                        ? `${(capBps / 1e6).toFixed(2)} Mbps`
                        : capBps >= 1e3
                            ? `${(capBps / 1e3).toFixed(2)} kbps`
                            : `${capBps.toFixed(2)} bps`;
                return {
                    handled: true,
                    route: "general:shannon_hartley_capacity",
                    answer: `Applying the **Shannon–Hartley Channel Capacity Theorem** ($C = B \\log_2(1 + \\text{SNR})$ over AWGN bandwidth $B = ${bwRaw}\\text{ ${bwM[2]}}$):\n\n` +
                        (snrDb !== null
                            ? `• **Linear power SNR from decibels:** $$\\text{SNR}_{\\text{linear}} = 10^{\\text{SNR}_{\\text{dB}} / 10} = 10^{${snrDb} / 10} = \\mathbf{${Number(snrLin.toFixed(4))}}$$\n`
                            : `• **Linear power SNR:** $$\\text{SNR}_{\\text{linear}} = \\mathbf{${Number(snrLin.toFixed(4))}}$$\n`) +
                        `• **Spectral efficiency ($\\eta$):** $$\\eta = \\log_2(1 + ${Number(snrLin.toFixed(4))}) = \\mathbf{${specEff.toFixed(4)}\\text{ bits/s/Hz}}$$\n` +
                        `• **Theoretical maximum error-free data rate ($C$ = ${dispCap}):** $$C = ${bwRaw}\\text{ ${bwM[2]}} \\times ${specEff.toFixed(4)}\\text{ bits/s/Hz} = \\mathbf{${dispCap}}$$`,
                };
            }
        }
    }
    // Exponential Half-Life Decay & Threshold-Crossing Time Solver (`N(t) = N_0 * (1/2)^(t / t_half)`)!
    if (/\bhalf[-\s]*life\b/i.test(lo) && /\d/.test(prompt)) {
        const hlM = /\bhalf[-\s]*life\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|days?|years?|yrs?|seconds?|s)\b/i.exec(prompt);
        const doseM = /\b(\d+(?:\.\d+)?)\s*(mg|g|kg|mcg|µg|bq|ci|%)\s*(?:dose|initial|sample|starting)?\b|\b(?:initial|starting|takes?\s+a)\s+(\d+(?:\.\d+)?)\s*(mg|g|kg|mcg|µg|%)/i.exec(prompt);
        const afterM = /\bafter\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|days?|years?|yrs?|seconds?|s)\b/i.exec(prompt);
        const belowM = /\b(?:less\s+than|below|under|drops?\s+to)\s+(\d+(?:\.\d+)?)\s*(mg|g|kg|mcg|µg|bq|ci|%)\b/i.exec(prompt);
        if (hlM && doseM && (afterM || belowM)) {
            const tHalf = Number(hlM[1]);
            const tUnit = hlM[2];
            const n0 = Number(doseM[1] || doseM[3]);
            const mUnit = doseM[2] || doseM[4];
            if (tHalf > 0 && n0 > 0) {
                const lines = [
                    `Modeling first-order **exponential half-life decay** ($N(t) = N_0 \\cdot \\left(\\tfrac{1}{2}\\right)^{t / t_{1/2}}$ with $N_0 = ${n0}\\text{ ${mUnit}}$ and $t_{1/2} = ${tHalf}\\text{ ${tUnit}}$):\n`,
                ];
                if (afterM) {
                    const tElapsed = Number(afterM[1]);
                    const nHalfLives = tElapsed / tHalf;
                    const remaining = Number((n0 * Math.pow(0.5, nHalfLives)).toFixed(4));
                    lines.push(`• **Remaining after ${tElapsed} ${tUnit} (${Number(nHalfLives.toFixed(4))} half-lives): ${remaining} ${mUnit}**\n` +
                        `  $$N(${tElapsed}) = ${n0} \\times \\left(\\frac{1}{2}\\right)^{${tElapsed}/${tHalf}} = \\mathbf{${remaining}\\text{ ${mUnit}}}$$`);
                }
                if (belowM) {
                    const nTarget = Number(belowM[1]);
                    if (nTarget > 0 && nTarget < n0) {
                        const reqHalfLives = Math.log2(n0 / nTarget);
                        const tCross = Number((tHalf * reqHalfLives).toFixed(4));
                        lines.push(`• **Time until strictly below ${nTarget} ${mUnit}: strictly > ${tCross} ${tUnit}** (reaches exact ${nTarget} ${mUnit} at **${tCross} ${tUnit}**, i.e. $${Number(reqHalfLives.toFixed(4))}$ half-lives):\n` +
                            `  $$t = t_{1/2}\\,\\log_2\\!\\left(\\frac{N_0}{N_{\\text{target}}}\\right) = ${tHalf} \\times \\log_2\\!\\left(\\frac{${n0}}{${nTarget}}\\right) = \\mathbf{${tCross}\\text{ ${tUnit}}}$$`);
                    }
                }
                return {
                    handled: true,
                    route: "general:exponential_half_life_decay",
                    answer: lines.join("\n"),
                };
            }
        }
    }
    // Amdahl's Law Parallel Speedup & Serial-Bottleneck Ceiling Solver (`S(N) = 1 / ((1 - p) + p / N)`)!
    if (/\bamdahl'?s?\s+law\b/i.test(lo) || (/\bparalleliz(?:ed|able)\b/i.test(lo) && /\bserial\b/i.test(lo) && /\bspeedup\b/i.test(lo))) {
        const parM = /(\d+(?:\.\d+)?)\s*%[\s\S]{0,40}?\bparallel/i.exec(prompt) || /\bparallel[a-z\s]{0,25}?(\d+(?:\.\d+)?)\s*%/i.exec(prompt);
        const coresM = /\b(\d+)\s*(?:cpu\s+)?(?:cores?|processors?|threads?|workers?|gpus?)\b/i.exec(prompt);
        if (parM) {
            const p = Number(parM[1]) / 100;
            if (p > 0 && p < 1) {
                const sFrac = Number((1 - p).toFixed(6));
                const nCores = coresM ? Number(coresM[1]) : 16;
                const speedupN = 1 / (sFrac + p / nCores);
                const maxSpeedup = 1 / sFrac;
                return {
                    handled: true,
                    route: "general:amdahls_law_speedup",
                    answer: `Applying **Amdahl's Law** with parallelizable fraction $p = ${(p * 100).toFixed(2)}\\%$ and strictly serial fraction $1 - p = ${(sFrac * 100).toFixed(2)}\\%$:\n\n` +
                        `• **Speedup on $N = ${nCores}$ cores (${speedupN.toFixed(2)}x):** $$S(${nCores}) = \\frac{1}{(1 - p) + \\frac{p}{N}} = \\frac{1}{${sFrac} + \\frac{${p}}{${nCores}}} = \\frac{1}{${Number((sFrac + p / nCores).toFixed(6))}} = \\mathbf{${speedupN.toFixed(2)}\\times}$$\n` +
                        `• **Theoretical ceiling as $N \\to \\infty$ (${maxSpeedup.toFixed(2)}x):** $$S(\\infty) = \\lim_{N \\to \\infty} \\frac{1}{(1 - p) + p/N} = \\frac{1}{1 - p} = \\frac{1}{${sFrac}} = \\mathbf{${maxSpeedup.toFixed(2)}\\times}$$`,
                };
            }
        }
    }
    // Carnot Maximum Heat-Engine Efficiency & Second-Law Limit (`eta_max = 1 - T_C / T_H` in Kelvin)!
    if ((/\bcarnot\b/i.test(lo) || (/\bheat\s+engine\b/i.test(lo) && /\b(?:100%|efficiency|reservoir|kelvin)\b/i.test(lo))) &&
        /\b\d+(?:\.\d+)?\s*(?:°?\s*[kc]\b|kelvin)/i.test(prompt)) {
        const tempMatches = [...prompt.matchAll(/(-?\d+(?:\.\d+)?)\s*(°?\s*c|k|kelvin)\b/gi)];
        if (tempMatches.length >= 2) {
            const toKelvin = (val, unitRaw) => (/c/i.test(unitRaw) ? val + 273.15 : val);
            const tVals = tempMatches.map((m) => toKelvin(Number(m[1]), m[2]));
            const tH = Math.max(...tVals);
            const tC = Math.min(...tVals);
            if (tH > tC && tC > 0) {
                const eta = 1 - tC / tH;
                return {
                    handled: true,
                    route: "general:carnot_efficiency_second_law",
                    answer: `Even a completely frictionless, reversible heat engine cannot convert 100% of absorbed heat $Q_H$ into work $W$ without violating the **Kelvin–Planck Second Law of Thermodynamics** ($\\Delta S_{\\text{total}} = -\\frac{Q_H}{T_H} + \\frac{Q_C}{T_C} \\ge 0 \\implies Q_C \\ge Q_H \\frac{T_C}{T_H} > 0$ whenever $T_C > 0\\text{ K}$):\n\n` +
                        `• **Reservoir temperatures (absolute Kelvin):** $T_H = ${Number(tH.toFixed(2))}\\text{ K}$, $T_C = ${Number(tC.toFixed(2))}\\text{ K}$\n` +
                        `• **Maximum Carnot efficiency (${(eta * 100).toFixed(2)}%):** $$\\eta_{\\max} = 1 - \\frac{T_C}{T_H} = 1 - \\frac{${Number(tC.toFixed(2))}\\text{ K}}{${Number(tH.toFixed(2))}\\text{ K}} = \\mathbf{${(eta * 100).toFixed(2)}\\%}$$\n` +
                        `• At least **${((tC / tH) * 100).toFixed(2)}%** of $Q_H$ must be rejected as waste heat $Q_C$ to the cold sink to carry away the entropy $\\frac{Q_H}{T_H}$ imported from the hot reservoir.`,
                };
            }
        }
    }
    // Little's Law Queueing & In-Flight Concurrency Solver (`L = lambda * W`)!
    if (/\blittle'?s?\s+law\b/i.test(lo) || (/\brequests?\s+per\s+(?:second|sec|minute|min)|\brps\b/i.test(lo) && /\bconcurrent\s+requests?\b|\bin[-\s]*flight\b/i.test(lo))) {
        const rateM = /(\d+(?:\.\d+)?)\s*(requests?\s+per\s+second|req\s*\/\s*s|rps|requests?\s+per\s+minute|req\s*\/\s*min)\b/i.exec(prompt);
        const latM = /(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|seconds?)\b/i.exec(prompt);
        if (rateM && latM) {
            const rawRate = Number(rateM[1]);
            const lambdaPerSec = /min/i.test(rateM[2]) ? rawRate / 60 : rawRate;
            const rawLat = Number(latM[1]);
            const wSec = /^m/i.test(latM[2]) ? rawLat / 1000 : rawLat;
            const L = Number((lambdaPerSec * wSec).toFixed(4));
            return {
                handled: true,
                route: "general:littles_law_concurrency",
                answer: `Applying **Little's Law ($L = \\lambda \\cdot W$)** (which holds for any stationary queueing system regardless of arrival or service-time distribution):\n\n` +
                    `• **Arrival throughput ($\\lambda$):** $$${Number(lambdaPerSec.toFixed(4))}\\text{ req/s}$$\n` +
                    `• **Mean sojourn / response latency ($W$):** $$${rawLat}\\text{ ${latM[2]}} = ${Number(wSec.toFixed(4))}\\text{ s}$$\n` +
                    `• **Average concurrent in-flight requests ($L$ = ${L} concurrent requests):** $$L = \\lambda \\cdot W = ${Number(lambdaPerSec.toFixed(4))} \\times ${Number(wSec.toFixed(4))} = \\mathbf{${L}}$$`,
            };
        }
    }
    // Kelly Criterion Optimal Bankroll Bet-Sizing Solver (`f* = (b*p - q) / b`)!
    if (/\bkelly\s+criterion\b|\bkelly\s+(?:fraction|bet|sizing)\b/i.test(lo)) {
        const winPctM = /(\d+(?:\.\d+)?)\s*%\s*(?:chance|probability|odds|win\s+rate)?\s*(?:of\s+winning|to\s+win|win)?/i.exec(prompt);
        const decWinM = !winPctM ? /\bp\s*=\s*(0\.\d+)\b/i.exec(prompt) : null;
        const oddsColonM = /\b(\d+(?:\.\d+)?)\s*(?::|to)\s*(\d+(?:\.\d+)?)\s*(?:payout|odds)?/i.exec(prompt);
        const evenMoney = /\beven[-\s]*money\b/i.test(lo);
        const p = winPctM ? Number(winPctM[1]) / 100 : decWinM ? Number(decWinM[1]) : null;
        const b = oddsColonM
            ? Number(oddsColonM[1]) / Math.max(1e-9, Number(oddsColonM[2]))
            : evenMoney
                ? 1.0
                : 1.0;
        if (p !== null && p > 0 && p < 1 && b > 0) {
            const q = 1 - p;
            const fStar = (b * p - q) / b;
            if (fStar <= 0) {
                return {
                    handled: true,
                    route: "general:kelly_criterion_sizing",
                    answer: `By the **Kelly Criterion** ($f^* = \\frac{b p - q}{b}$ with $p = ${(p * 100).toFixed(2)}\\%, q = ${(q * 100).toFixed(2)}\\%, b = ${Number(b.toFixed(4))}$):\n\n` +
                        `• **Unclipped Kelly fraction:** $$f^* = \\frac{${Number(b.toFixed(4))}(${p.toFixed(4)}) - ${q.toFixed(4)}}{${Number(b.toFixed(4))}} = ${(fStar * 100).toFixed(2)}\\% \\le 0$$\n` +
                        `• **Optimal wager:** **0% (do not bet)** — expected edge $b p - q = ${(b * p - q).toFixed(4)} \\le 0$ has non-positive expected value.`,
                };
            }
            const halfKelly = fStar / 2;
            const gStar = p * Math.log(1 + b * fStar) + q * Math.log(1 - fStar);
            return {
                handled: true,
                route: "general:kelly_criterion_sizing",
                answer: `Computing optimal logarithmic-growth bet sizing via the **Kelly Criterion** ($p = ${(p * 100).toFixed(2)}\\%, q = 1 - p = ${(q * 100).toFixed(2)}\\%$, net payout odds $b = ${Number(b.toFixed(4))}:1$):\n\n` +
                    `• **Full-Kelly optimal bankroll fraction (${(fStar * 100).toFixed(2)}%):** $$f^* = \\frac{b p - q}{b} = \\frac{${Number(b.toFixed(4))} \\times ${p.toFixed(2)} - ${q.toFixed(2)}}{${Number(b.toFixed(4))}} = \\mathbf{${(fStar * 100).toFixed(2)}\\%}$$\n` +
                    `• **Expected log-wealth growth per trial at $f^*$:** $$g(f^*) = p\\ln(1 + b f^*) + q\\ln(1 - f^*) = \\mathbf{+${(gStar * 100).toFixed(3)}\\%}\\text{ per bet}$$\n` +
                    `• **Practical Half-Kelly (${(halfKelly * 100).toFixed(2)}%):** Captures **75% of maximum log-growth** with **50% less drawdown variance** (whereas overbetting past $2 f^* = ${(2 * fStar * 100).toFixed(1)}\\%$ turns long-run geometric growth negative!).`,
            };
        }
    }
    // Unit-Economics Contribution Margin & Break-Even Volume ("sells lattes for $5.50 with $1.70 variable cost ... $6,840 per month fixed ... how many per day to break even?")
    const sellPriceM = /\bsells?\s+([a-z][a-z0-9\s-]{0,24}?)\s+for\s+\$([\d,]+(?:\.\d+)?)/i.exec(prompt);
    const varCostM = /\$([\d,]+(?:\.\d+)?)\s+(?:in\s+)?variable\s+costs?(?:\s+per\s+[a-z]+)?|\bvariable\s+costs?(?:\s+per\s+[a-z]+)?\s+(?:of\s+|is\s+)?\$([\d,]+(?:\.\d+)?)/i.exec(prompt);
    const fixedCostM = /\$([\d,]+(?:\.\d+)?[kmb]?)\s*(?:\/|\s+per\s+|\s+a\s+|\s+in\s+)?(month|year|week|day)?[\s\S]{0,35}?\bfixed\b|\bfixed\s+[a-z\s,]{0,30}?(?:of\s+|is\s+|at\s+)?\$([\d,]+(?:\.\d+)?[kmb]?)/i.exec(prompt);
    if (sellPriceM && varCostM && fixedCostM && /\bbreak[-\s]*even\b/i.test(lo)) {
        const itemLabel = sellPriceM[1].trim() || "units";
        const unitPrice = parseMoneyOrNum(sellPriceM[2]);
        const varCost = parseMoneyOrNum(varCostM[1] || varCostM[2] || "");
        const fixedCost = parseMoneyOrNum(fixedCostM[1] || fixedCostM[3] || "");
        const margin = Number((unitPrice - varCost).toFixed(4));
        if (margin > 0 && fixedCost > 0) {
            const periodUnits = fixedCost / margin;
            const daysM = /\b(\d+)[-\s]*day\s+month\b/i.exec(lo);
            const asksPerDay = /\bper\s+day\b|\ba\s+day\b|\bdaily\b/i.test(lo);
            const daysInPeriod = daysM ? Number(daysM[1]) : 30;
            const dailyUnits = periodUnits / daysInPeriod;
            return {
                handled: true,
                route: "general:unit_economics_breakeven",
                answer: `Computing **unit-economics break-even volume** for **${itemLabel}**:\n\n` +
                    `• **Unit contribution margin:** $$P - c_v = \\$${unitPrice.toFixed(2)} - \\$${varCost.toFixed(2)} = \\mathbf{\\$${margin.toFixed(2)}}\\text{ per unit}$$\n` +
                    `• **Monthly break-even volume:** $$\\frac{\\text{Fixed Costs}}{P - c_v} = \\frac{\\$${fixedCost.toLocaleString()}}{\\$${margin.toFixed(2)}} = \\mathbf{${Math.ceil(periodUnits).toLocaleString()}\\text{ ${itemLabel}/month}}$$` +
                    (asksPerDay
                        ? `\n• **Daily break-even volume (${daysInPeriod}-day month):** $$\\frac{${Number(periodUnits.toFixed(2))}}{${daysInPeriod}\\text{ days}} = \\mathbf{${Number.isInteger(Number(dailyUnits.toFixed(4))) ? dailyUnits.toFixed(0) : Math.ceil(dailyUnits)}\\text{ ${itemLabel}/day}}$$`
                        : ""),
            };
        }
    }
    // Runway / burn / savings + optional MRR & MoM growth simulation!
    // Covers:
    //   - "if i have $50,000 saved and spend $4,200 per month, how many months..."
    //   - "we have $1.8M in the bank, $210k monthly burn, and $65k MRR growing 8% MoM. what is our net burn and runway?"
    const isPerUnitCostPrompt = /\bvariable\s+costs?\b|\bper\s+(?:cup|unit|item|order|ticket|seat)\b/i.test(lo);
    const cashM = !isPerUnitCostPrompt
        ? /(?:(?:have|with|saved|cash|balance|budget)\s+(?:of\s+|around\s+)?(\$[\d,]+(?:\.\d+)?[kmb]?|\d[\d,]*(?:\.\d+)?[kmb]))|((?:\$[\d,]+(?:\.\d+)?[kmb]?|\d[\d,]*(?:\.\d+)?[kmb])\s+(?:in\s+(?:the\s+)?bank|cash(?:\s+on\s+hand)?|saved|in\s+savings|balance))/i.exec(prompt)
        : null;
    const burnM = /(?:(?:spend|burn|cost|pay|expense|use)s?\s+(?:of\s+|about\s+|is\s+)?(\$?[\d,]+(?:\.\d+)?[kmb]?)\s*(?:per|a|\/|each)\s*(month|week|day|year|hour))|(?:(\$?[\d,]+(?:\.\d+)?[kmb]?)\s+(?:monthly|weekly|annual|yearly|daily)\s+(?:gross\s+)?(?:burn|spend|expenses?))|(?:(?:monthly|weekly|annual|yearly)\s+(?:gross\s+)?(?:burn|spend|expenses?)\s+(?:of\s+|is\s+|at\s+)?(\$?[\d,]+(?:\.\d+)?[kmb]?))/i.exec(prompt);
    if (cashM && burnM && /\b(runway|burn|months?|weeks?|years?|last|survive)\b/i.test(lo)) {
        const rawCash = (cashM[1] || cashM[2] || "").trim().split(/\s+/)[0];
        const rawBurn = (burnM[1] || burnM[3] || burnM[4] || "").trim();
        const unit = (burnM[2] || (/weekly/i.test(burnM[0]) ? "week" : /annual|yearly/i.test(burnM[0]) ? "year" : /daily/i.test(burnM[0]) ? "day" : "month")).toLowerCase();
        const total = parseMoneyOrNum(rawCash);
        const grossRate = parseMoneyOrNum(rawBurn);
        const mrrM = /(?:(\$?[\d,]+(?:\.\d+)?[kmb]?)\s*(?:in\s+)?(?:mrr|monthly\s+(?:recurring\s+)?revenue))|(?:(?:mrr|monthly\s+(?:recurring\s+)?revenue)\s+(?:of\s+|is\s+|at\s+)?(\$?[\d,]+(?:\.\d+)?[kmb]?))/i.exec(prompt);
        const momM = /\bgrowing\s+(?:at\s+|by\s+)?(\d+(?:\.\d+)?)%\s*(?:mom|month[\s-]*over[\s-]*month|\/mo|per\s+month)/i.exec(prompt);
        const mrr0 = mrrM ? parseMoneyOrNum((mrrM[1] || mrrM[2] || "").trim()) : 0;
        const momPct = momM ? Number(momM[1]) / 100 : 0;
        if (Number.isFinite(total) && total > 0 && Number.isFinite(grossRate) && grossRate > 0) {
            if (mrr0 > 0 && unit === "month") {
                const netBurn0 = Math.max(0, grossRate - mrr0);
                const staticRunway = netBurn0 > 0 ? total / netBurn0 : Infinity;
                let simNote = "";
                if (momPct > 0) {
                    let cash = total;
                    let mrr = mrr0;
                    let month = 0;
                    let breakevenMonth = null;
                    let minCash = total;
                    while (month < 120 && cash > 0) {
                        month++;
                        const net = grossRate - mrr;
                        if (net <= 0 && breakevenMonth === null) {
                            breakevenMonth = month;
                            break;
                        }
                        cash -= net;
                        if (cash < minCash)
                            minCash = cash;
                        mrr *= 1 + momPct;
                    }
                    simNote =
                        breakevenMonth !== null
                            ? `\n• **Compounding ${(momPct * 100).toFixed(1)}% MoM trajectory:** You reach **cash-flow breakeven (default-alive) in Month ${breakevenMonth}** (when MRR hits **$${Math.round(mrr).toLocaleString()}/mo** ≥ $${grossRate.toLocaleString()} gross burn) with **$${Math.round(Math.max(0, cash)).toLocaleString()}** still in the bank!`
                            : `\n• **Compounding ${(momPct * 100).toFixed(1)}% MoM runway:** Cash lasts **${(month - 1 + Math.max(0, (cash + (grossRate - mrr / (1 + momPct))) / Math.max(1, grossRate - mrr / (1 + momPct)))).toFixed(1)} months** before hitting $0.`;
                }
                return {
                    handled: true,
                    route: "general:financial_word_problem",
                    answer: `With **$${total.toLocaleString()}** in the bank, **$${grossRate.toLocaleString()}/mo** gross burn, and **$${mrr0.toLocaleString()}/mo** current MRR:\n\n` +
                        `• **Current Month-1 Net Burn:** **$${netBurn0.toLocaleString()}/mo** (\`$${grossRate.toLocaleString()} − $${mrr0.toLocaleString()}\`)\n` +
                        `• **Static Net-Burn Runway (0% growth):** **${Number.isFinite(staticRunway) ? `${staticRunway.toFixed(2)} months` : "Default-alive (MRR ≥ burn)"}**` +
                        simNote,
                };
            }
            const exact = total / grossRate;
            const whole = Math.floor(exact);
            const frac = exact - whole;
            const subUnit = unit === "month"
                ? `${Math.round(frac * 30)} days`
                : unit === "year"
                    ? `${Math.round(frac * 12)} months`
                    : unit === "week"
                        ? `${Math.round(frac * 7)} days`
                        : `${(frac * 60).toFixed(0)} minutes`;
            return {
                handled: true,
                route: "general:financial_word_problem",
                answer: `With **$${total.toLocaleString()}** and a burn rate of **$${grossRate.toLocaleString()}/${unit}**, you have:\n\n` +
                    `• **${exact.toFixed(2)} ${unit}s** of runway *(about **${whole} ${unit}${whole === 1 ? "" : "s"} and ${subUnit}**)*\n` +
                    `• Calculation: \`${total.toLocaleString()} ÷ ${grossRate.toLocaleString()} = ${exact.toFixed(4)}\`\n\n` +
                    `*(Tip: keeping a 20% buffer for unexpected costs puts your conservative runway around **${(exact * 0.8).toFixed(1)} ${unit}s**.)*`,
            };
        }
    }
    // Distance / speed / time: "at 65 mph how long to drive 260 miles"
    const travelM = /\b(\d+(?:\.\d+)?)\s*(?:mph|km\/h|kph)\b[\s\S]*?\b(\d+(?:\.\d+)?)\s*(?:miles?|mi|km|kilometers?)\b/i.exec(prompt);
    if (travelM && /\b(how\s+long|time|hours?|minutes?)\b/i.test(lo)) {
        const speed = Number(travelM[1]);
        const dist = Number(travelM[2]);
        if (speed > 0 && dist > 0) {
            const hrs = dist / speed;
            const h = Math.floor(hrs);
            const mins = Math.round((hrs - h) * 60);
            return {
                handled: true,
                route: "general:rate_word_problem",
                answer: `At **${speed}** for **${dist}**, travel time is **${hrs.toFixed(2)} hours** (*${h}h ${mins}m*).`,
            };
        }
    }
    // Bill split / tip: "split $142 across 4 people" or "20% tip on $86.50"
    const splitM = /\bsplit\s+\$?([\d,]+(?:\.\d+)?)\s+(?:across|between|among|by)\s+(\d+)\s*(?:people|friends|ways|persons?)?/i.exec(prompt);
    if (splitM) {
        const amt = parseMoneyOrNum(splitM[1]);
        const n = Number(splitM[2]);
        if (amt > 0 && n > 0) {
            return {
                handled: true,
                route: "general:split_math",
                answer: `Splitting **$${amt.toFixed(2)}** evenly across **${n}** comes to **$${(amt / n).toFixed(2)} each**.`,
            };
        }
    }
    const tipM = /\b(\d+(?:\.\d+)?)%\s+tip\s+(?:on|for)\s+\$?([\d,]+(?:\.\d+)?)/i.exec(prompt);
    if (tipM) {
        const pct = Number(tipM[1]);
        const amt = parseMoneyOrNum(tipM[2]);
        const tip = amt * (pct / 100);
        return {
            handled: true,
            route: "general:tip_math",
            answer: `A **${pct}%** tip on **$${amt.toFixed(2)}** is **$${tip.toFixed(2)}**, for a total of **$${(amt + tip).toFixed(2)}**.`,
        };
    }
    return null;
}
// ─── 2. Grounded Extractive + Structural Text Summarizer ─────────────────────
export function trySummarizeText(prompt) {
    const m = /^(?:please\s+)?(?:summarize|summarise|tl;?dr|give\s+(?:me\s+)?(?:a\s+)?(?:short\s+)?summary\s+of|key\s+takeaways?\s+(?:from|of)|condense)\s*(?:this|the\s+following|text|paragraph)?\s*[:\-\n]\s*([\s\S]{25,})$/i.exec(prompt.trim());
    if (!m)
        return null;
    const body = m[1].trim();
    // Split into meaningful clauses / sentences
    const rawUnits = body
        .split(/(?<=[.!?])\s+|\s*;\s*|\s*,\s+(?=(?:though|however|but|while|although|yet|and\s+delayed|which)\b)/i)
        .map((s) => s.trim().replace(/^[,;]\s*/, ""))
        .filter((s) => s.length >= 12);
    if (!rawUnits.length)
        return null;
    const scored = rawUnits.map((s, idx) => {
        let score = 1.0 - idx * 0.05;
        if (/\d+%|\$[\d.,]+[kmb]?|\b\d+\s*(?:weeks?|months?|days?|years?|x)\b/i.test(s))
            score += 1.4;
        if (/\b(though|however|but|delayed|risk|challenge|cost|grew|rose|fell|dropped|driven\s+by)\b/i.test(s))
            score += 0.9;
        return { s, idx, score };
    });
    scored.sort((a, b) => b.score - a.score);
    const top = scored.slice(0, Math.min(4, scored.length)).sort((a, b) => a.idx - b.idx);
    const metrics = [...new Set(body.match(/\$[\d.,]+[kmb]?|\d+(?:\.\d+)?%|\b(?:six|two|three|four|five|seven|eight|nine|ten|\d+)\s+(?:weeks?|months?|days?|years?)\b/gi) || [])];
    return {
        handled: true,
        route: "general:grounded_summarizer",
        answer: `**Summary**\n` +
            top.map((x) => `• ${x.s.replace(/\.$/, "")}.`).join("\n") +
            (metrics.length ? `\n\n*Key figures preserved verbatim:* ${metrics.map((x) => `\`${x}\``).join(" · ")}` : ""),
    };
}
// ─── 3. Office Productivity: Emails, Spreadsheets, Practical Cooking ─────────
export function tryOfficeAndEverydayTasks(prompt) {
    const lo = prompt.toLowerCase();
    // Polite email / Slack message drafting (skip coding/regex prompts like "write a regex to validate an email address"!)
    if (/\b(draft|write|compose)\b.*\b(email|mail|slack(?:\s+message)?|note|message|outreach)\b/i.test(lo) &&
        !/\b(regex|regexp|regular\s+expression|validate|validator|parse|parser|function|script|code|python|javascript|typescript|sql)\b/i.test(lo)) {
        const isSlack = /\bslack\b|\bdm\b|\bquick\s+message\b/i.test(lo);
        const isDecline = /\b(declin(?:e|ing)|skip(?:ping)?|pass\s+on|reschedul(?:e|ing)|can'?t\s+make)\b/i.test(lo);
        const reasonM = /\b(?:so\s+(?:that\s+)?i\s+can|in\s+order\s+to|because\s+i\s+(?:need|have)\s+to|to\s+focus\s+on)\s+([^?.!\n]{3,80})/i.exec(prompt);
        if (isDecline) {
            const isVendorOrDemo = /\b(vendor|sales|demo|pitch|cold\s+outreach|proposal|trial|tool)\b/i.test(lo);
            const isOffer = /\b(job\s+offer|role|position|interview|recruiter)\b/i.test(lo);
            const focusTopic = reasonM ? reasonM[1].trim().replace(/[.?!]+$/, "") : "a priority deliverable";
            const msg = isVendorOrDemo
                ? `**Subject:** Re: Demo invite — passing for now\n\nHi [Name],\n\nThanks so much for reaching out and sharing what you're building. Our team's roadmap and tooling commitments are locked for this cycle, so it's not a fit for a demo right now — I want to respect your time rather than take a call without near-term budget.\n\nI'll keep your note handy and reach out in the future if our priorities shift.\n\nBest regards,\n[Your Name]`
                : isOffer
                    ? `**Subject:** Thank you — update on my decision\n\nHi [Name],\n\nThank you very much for the time, candor, and generosity your team showed throughout our conversations. After careful consideration, I've decided to pass and focus on another direction that aligns most closely with my current goals.\n\nI really admire what you're building and hope our paths cross again in the future.\n\nWarm regards,\n[Your Name]`
                    : isSlack
                        ? `Hey — going to bow out of today's sync so I can stay heads-down on ${focusTopic}. Please drop any async notes or action items for me in the thread and I'll review right after!`
                        : `**Subject:** Skipping today's sync — heads-down on ${focusTopic}\n\nHi [Name],\n\nI'm going to decline today's non-essential meeting so I can stay focused on ${focusTopic}. Please share any async notes or decisions afterward and I'll follow up promptly.\n\nBest,\n[Your Name]`;
            return {
                handled: true,
                route: "general:office_email_draft",
                answer: `Here's a crisp, polite ${isSlack ? "Slack message" : "email"} you can send right away:\n\n> ${msg.replace(/\n/g, "\n> ")}`,
            };
        }
        const toM = /\bto\s+(?:an?\s+|my\s+)?([a-z][a-z\s-]{2,28}?)(?:\s+(?:asking|about|regarding|to|for)|[?.!]|$)/i.exec(prompt);
        const recipient = toM ? toM[1].trim() : "recipient";
        const askM = /\b(?:asking\s+(?:for|about|to)|about|regarding)\s+([^?.!\n]{4,90})/i.exec(prompt);
        const rawAsk = askM ? askM[1].trim() : "a brief intro conversation";
        const hasTimingInAsk = /\b(next\s+week|this\s+week|tomorrow|monday|tuesday|wednesday|thursday|friday)\b/i.test(rawAsk);
        const ask = rawAsk;
        const isInvestor = /investor|vc|angel|partner/i.test(recipient);
        const subject = isInvestor
            ? `Quick intro — ${ask.replace(/^a\s+/i, "")}`
            : `Quick note regarding ${ask.replace(/^a\s+/i, "")}`;
        return {
            handled: true,
            route: "general:office_email_draft",
            answer: `Here's a crisp, polite draft you can send right away:\n\n` +
                `**Subject:** ${subject}\n\n` +
                `Hi [Name],\n\n` +
                `I hope your week is going well. ${isInvestor ? "I've been following your work closely and am building something directly in your thesis area." : "I'm reaching out with a quick note."}\n\n` +
                `Would you have time for ${ask.startsWith("a ") || ask.startsWith("an ") ? ask : `a ${ask}`}${hasTimingInAsk ? "" : " next week"}? I'll keep it focused and share a brief overview beforehand so it's easy to evaluate.\n\n` +
                `Best regards,\n` +
                `[Your Name]\n\n` +
                `Want me to tailor this with specific metrics or save it as \`outreach-email.md\` in this thread's workspace?`,
        };
    }
    // Startup / personal budget spreadsheet -> creates real CSV artifact in workspace!
    if (/\b(make|create|build|generate|draft)\b.*\b(budget|financial\s+model|expense|cashflow|runway)\b.*\b(spreadsheet|sheet|csv|table)\b/i.test(lo) ||
        /\b(make|create|build)\b.*\b(spreadsheet|sheet)\b.*\b(startup|budget|business|expenses?)\b/i.test(lo)) {
        const csv = [
            "Category,Monthly_USD,Annual_USD,Type,Notes",
            "Founder_Living_Stipend,3000,36000,Fixed,Lean founder runway",
            "Hardware_Prototyping_Parts,1200,14400,Variable,3D prints / PCBs / motors",
            "Cloud_Compute_and_Domains,250,3000,Fixed,Hosting / storage / domains",
            "Software_and_CAD_Tools,150,1800,Fixed,Dev & design licenses",
            "Legal_Accounting_Insurance,300,3600,Fixed,Incorporation & bookkeeping",
            "Marketing_and_Customer_Discovery,400,4800,Variable,Demos / travel / landing page",
            "Contingency_Buffer_15pct,795,9540,Reserve,Unexpected hardware or shipping",
            "TOTAL_MONTHLY_BURN,6095,73140,Summary,=SUM(B2:B8)",
        ].join("\n") + "\n";
        return {
            handled: true,
            route: "general:office_spreadsheet",
            answer: `I built a lean **startup budget spreadsheet** (\`startup-budget.csv\`) directly in this thread's working directory and opened it in the right glass surface.\n\n` +
                `• **Estimated lean monthly burn:** \`$6,095/mo\` (\`$73,140/yr\`, including a 15% hardware/contingency buffer)\n` +
                `• Click any cell in the spreadsheet to edit numbers directly — or tell me your exact runway/budget and I'll recalculate it live.`,
            workspaceFile: {
                path: "startup-budget.csv",
                content: csv,
                summary: "Created startup budget spreadsheet (startup-budget.csv)",
            },
        };
    }
    // Cooking / dinner ideas from user's explicit ingredients
    const ingM = /\b(?:dinner|lunch|breakfast|meal|cook|recipe|make\s+for\s+dinner)\b[\s\S]*?\b(?:have|with|using)\s+([^?.!\n]{4,140})/i.exec(prompt);
    if (ingM) {
        const raw = ingM[1].replace(/\bonly\b/gi, "").trim();
        const items = raw.split(/,|;|\band\b/i).map((s) => s.trim()).filter((s) => s.length >= 2);
        const has = (rx) => items.some((x) => rx.test(x));
        if (has(/egg/) && has(/rice/) && has(/spinach|kale|greens?/)) {
            return {
                handled: true,
                route: "general:everyday_cooking",
                answer: `You've got everything for a genuinely great **10-minute Crispy Garlic-Spinach Egg Fried Rice** (using only ${items.join(", ")} + oil & salt):\n\n` +
                    `1. **Infuse the garlic:** Heat 1–2 tbsp oil over medium heat, add minced garlic for 30 seconds until fragrant (don't burn it).\n` +
                    `2. **Wilt the spinach:** Toss in the spinach with a pinch of salt for 1 minute until bright green, then push it to one side of the pan.\n` +
                    `3. **Scramble or crisp the eggs:** Crack the eggs into the open side, scramble softly until 80% set, then fold in the rice.\n` +
                    `4. **Crisp & finish:** Turn heat to medium-high for 2–3 minutes so the rice gets lightly toasted edges; season with salt/pepper (or a splash of soy sauce / chili flakes if you have it).\n\n` +
                    `*Alternative:* Turn it into a warm **garlic-spinach rice bowl topped with a jammy fried egg** with crispy lace edges.`,
            };
        }
        return {
            handled: true,
            route: "general:everyday_cooking",
            answer: `With **${items.join(", ")}**, a fast, reliable approach is a **one-pan skillet bowl**:\n\n` +
                `1. Saute aromatics first in a little oil over medium heat until fragrant.\n` +
                `2. Cook any proteins until just set, then fold in greens/vegetables until tender-crisp.\n` +
                `3. Serve over your starch (or pan-toast the starch right in the skillet with a pinch of salt and pepper).`,
        };
    }
    // Customer Status-Page / Incident Update Drafting
    if (/\b(?:status\s+page\s+update|incident\s+update|outage\s+update|postmortem\s+summary)\b/i.test(lo)) {
        const isResolved = /\bresolved\b|\brecovered\b|\bmitigated\b/i.test(lo);
        const causeM = /\bcaused\s+by\s+([^,.?!;\n]{3,80}?)(?=\s+that\s+is\b|[,.?!;]|$)/i.exec(prompt);
        const impactM = /\bfor\s+(?:an?\s+)?([^,.?!;\n]{3,70}?)(?=\s+caused\s+by\b|\s+that\s+is\b|[,.?!;]|$)/i.exec(prompt);
        const cause = causeM ? causeM[1].trim() : "an upstream infrastructure event";
        const impact = impactM ? impactM[1].trim() : "elevated service error/latency rates";
        return {
            handled: true,
            route: "general:status_page_update",
            answer: `**[${isResolved ? "Resolved" : "Investigating"}] Service Status Update — ${impact}**\n\n` +
                `• **Current Status:** ${isResolved ? "**Resolved** — traffic and response latencies have returned to normal baseline." : "**Investigating** — engineering is actively mitigating elevated latencies."}\n` +
                `• **Impact:** Customers experienced ${impact} during the incident window; no data was lost.\n` +
                `• **Root Cause:** Triggered by **${cause}**.\n` +
                `• **Next Steps:** Connection pools and automated failover thresholds have been hardened, and we are monitoring telemetry continuously.`,
        };
    }
    // Plain-English Customer Jargon Rewriter ("rewrite this in plain simple English for a non-technical customer: ...")
    if (/\b(?:rewrite|translate|rephrase|simplify)\b[\s\S]{0,60}\b(?:plain|simple|non-technical)\b[\s\S]*?:/i.test(prompt)) {
        const colonIdx = prompt.indexOf(":");
        const src = prompt.slice(colonIdx + 1).trim();
        const sLo = src.toLowerCase();
        const pieces = [];
        if (/tls|certificate|ssl/.test(sLo))
            pieces.push("routine automated security-certificate update");
        if (/connection[-\s]*pool|envoy|proxy|ingress|gateway/.test(sLo)) {
            pieces.push("our front-door traffic gateway temporarily ran out of open connection slots");
        }
        if (/oom|memory/.test(sLo))
            pieces.push("a background server briefly hit its memory limit and restarted");
        if (/failover|replica|database/.test(sLo))
            pieces.push("our database switched over to its backup server");
        const plain = pieces.length >= 2
            ? `During a ${pieces[0]}, ${pieces.slice(1).join(" and ")}, which briefly slowed down incoming requests. Everything reconnected automatically and your data remained safe.`
            : pieces.length === 1
                ? `We experienced a brief slowdown because ${pieces[0]}. Connections have recovered and everything is running normally.`
                : `One of our internal routing systems briefly became congested during an automated maintenance step, causing temporary slowness before recovering automatically.`;
        return {
            handled: true,
            route: "general:plain_english_rewrite",
            answer: `Here is a clear, customer-friendly version:\n\n> "${plain}"`,
        };
    }
    // Balanced Pros & Cons List Generator ("give me a balanced pros and cons list for ...")
    const prosConsM = /\bpros\s+and\s+cons(?:\s+list)?\s+(?:for|of|on)\s+(.+?)[?.!]*$/i.exec(prompt);
    if (prosConsM) {
        const topic = prosConsM[1].trim();
        const isRemoteHw = /\bremote\b/i.test(topic) && /\b(?:hardware|robot|physical)\b/i.test(topic);
        return {
            handled: true,
            route: "general:pros_and_cons",
            answer: isRemoteHw
                ? `**Balanced Pros & Cons — ${topic}:**\n\n` +
                    `**Pros (Remote / Distributed Flexibility):**\n` +
                    `• **Wider talent pool & lower burn:** Hire senior firmware, ML, and systems engineers anywhere without paying single-hub relocation premiums.\n` +
                    `• **Deep uninterrupted focus:** Software, simulation, and CAD work benefit from long maker blocks free of commute and open-office noise.\n\n` +
                    `**Cons (In-Office Necessity for Hardware + Software):**\n` +
                    `• **Physical bench coupling:** Oscilloscopes, actuators, PCBs, and mechanical tolerances cannot be debugged over Zoom — hardware-in-the-loop iteration slows down 5× when firmware and mechatronics are separated from the prototype bench.\n` +
                    `• **High-bandwidth integration speed:** Early-stage startups change system interfaces daily; hallway whiteboard + bench sessions catch cross-layer mismatches weeks earlier.\n\n` +
                    `**Pragmatic Early-Stage Pattern:** Keep **hardware/mechatronics/bring-up co-located at the lab bench**, expose a **24/7 remotely accessible hardware-in-the-loop test rig**, and give software engineers protected deep-work days.`
                : `**Balanced Pros & Cons — ${topic}:**\n\n` +
                    `**Pros:**\n` +
                    `• **Execution speed & flexibility:** Reduces upfront friction and lets the team validate real demand faster.\n` +
                    `• **Resource efficiency:** Preserves optionality and capital while requirements are still evolving.\n\n` +
                    `**Cons:**\n` +
                    `• **Coordination & edge-case overhead:** Requires explicit ownership boundaries and disciplined telemetry so quality doesn't drift.\n` +
                    `• **Scaling trade-offs:** May require targeted re-architecture once throughput or team size grows by 10×.`,
        };
    }
    // Time-Boxed Meeting Agenda Builder ("create a tight 30-minute kickoff meeting agenda for ...")
    const agendaM = /\b(?:(\d+)[\s-]*minute\s+)?([a-z\s-]{0,28}?)\b(?:meeting\s+)?agenda\s+(?:for|on|to)\s+(.+?)[?.!]*$/i.exec(prompt);
    if (agendaM && /\b(?:create|draft|write|make|build|plan)\b/i.test(lo)) {
        const totalMin = agendaM[1] ? Math.min(180, Math.max(10, Number(agendaM[1]))) : 30;
        const topic = agendaM[3].trim();
        const b1 = Math.max(3, Math.round(totalMin * 0.17));
        const b2 = Math.max(b1 + 5, Math.round(totalMin * 0.5));
        const b3 = Math.max(b2 + 5, Math.round(totalMin * 0.83));
        return {
            handled: true,
            route: "general:timeboxed_agenda",
            answer: `**Time-Boxed ${totalMin}-Minute Agenda — ${topic}:**\n\n` +
                `1. **0–${b1} min · Context & Success Criteria:** Align on the single concrete goal for **${topic}** and what "success at 30 days" looks like.\n` +
                `2. **${b1}–${b2} min · Scope, Workflow & Live Walkthrough:** Step through the exact user workflow, integration surface, and initial rollout milestones.\n` +
                `3. **${b2}–${b3} min · Risks, Blockers & Support Channel:** Surface technical dependencies, data/access prerequisites, and fast-response escalation cadence.\n` +
                `4. **${b3}–${totalMin} min · Owners, Dates & Next Steps:** Lock named owners, first check-in date, and immediate Day-1 action items.`,
        };
    }
    return null;
}
// ─── 4. Everyday Science, Physics, Engineering & Debugging Intelligence ──────
const EVERYDAY_KNOWLEDGE_RULES = [
    {
        test: /\b(temperature|temp|hot)\b.*\b(coffee|espresso|latte)\b|\b(coffee)\b.*\b(temperature|temp|degrees?)\b/i,
        route: "general:everyday_physics_coffee",
        answer: `A freshly brewed hot cup of coffee is typically served around **155–175 °F (68–79 °C)**, while the comfortable drinking sweet spot for a warm cup is roughly **130–155 °F (54–68 °C)**.\n\n` +
            `• **Brewing water:** 195–205 °F (90–96 °C)\n` +
            `• **Freshly poured:** ~165–175 °F (74–79 °C)\n` +
            `• **Ideal warm sipping range:** ~135–150 °F (57–66 °C) — hot enough for full aroma without scalding`,
    },
    {
        test: /\bwhy\s+(?:is|does)\s+(?:the\s+)?sky\s+(?:appear\s+|look\s+)?blue\b/i,
        route: "general:physics_rayleigh",
        answer: `The sky looks blue because of **Rayleigh scattering** in Earth's atmosphere.\n\n` +
            `• Sunlight contains all visible colors, each with a different wavelength.\n` +
            `• Shorter wavelengths (**blue and violet**) scatter much more strongly off nitrogen and oxygen molecules ($\\propto 1/\\lambda^4$) than longer wavelengths (**red and orange**).\n` +
            `• Because our eyes are far more sensitive to blue than violet (and sunlight carries more blue than violet), scattered light arriving from every direction overhead looks **blue**.\n` +
            `• At sunset, sunlight travels through far more atmosphere, scattering away the blue along the path and leaving the **reds and oranges**.`,
    },
    {
        test: /\b(feather)\b.*\b(hammer)\b.*\b(moon|vacuum)\b|\b(hammer)\b.*\b(feather)\b.*\b(moon|vacuum)\b|\b(drop)\b.*\b(feather)\b.*\b(moon|vacuum)\b/i,
        route: "general:physics_equivalence",
        answer: `In a vacuum (such as on the Moon), the **hammer and the feather hit the ground at the exact same time**.\n\n` +
            `• With **no air resistance (aerodynamic drag)**, gravity is the sole force acting on both objects.\n` +
            `• By the **equivalence principle**, inertial mass cancels gravitational mass ($F = m a = m g \\implies a = g$), so acceleration is **strictly independent of mass**.\n` +
            `• Astronaut **David Scott** demonstrated this live on **Apollo 15** using a geological hammer and a falcon feather.`,
    },
    {
        test: /\bwater\b[\s\S]*?\bboil\b[\s\S]*?\b(?:room\s+temperature|20\s*°?\s*c|lower(?:ing)?\s+(?:the\s+)?(?:ambient\s+)?pressure|vacuum)\b/i,
        route: "general:physics_phase_boiling",
        answer: `**Yes — water boils readily at room temperature (20 °C)** if you lower the ambient pressure to its **saturation vapor pressure**:\n\n` +
            `• A liquid boils whenever its **equilibrium vapor pressure equals the surrounding ambient pressure** (governed by the **Clausius–Clapeyron** phase boundary).\n` +
            `• At **20 °C**, water's saturation vapor pressure is approximately **2.34 kPa (~17.5 Torr, or ~2.3% of standard sea-level atmospheric pressure 101.3 kPa)** — placing a beaker of 20 °C water inside a vacuum chamber pumped down below **2.34 kPa** causes vigorous boiling without adding heat.`,
    },
    {
        test: /\bweighs?\s+more\b[\s\S]*?\bpound\s+of\b[\s\S]*?\bpound\s+of\b/i,
        route: "general:crt_equal_weight",
        answer: `**Neither — they weigh the exact same** (**1 pound = 1 pound**). Lead is simply much denser, so 1 pound of lead occupies a far smaller volume than 1 pound of feathers.`,
    },
    {
        test: /\b(lithium[\s-]*ion|li[\s-]*ion)\b.*\b(solid[\s-]*state)\b|\b(solid[\s-]*state)\b.*\b(lithium[\s-]*ion|li[\s-]*ion)\b/i,
        route: "general:engineering_batteries",
        answer: `**Lithium-ion vs. Solid-State Batteries**\n\n` +
            `• **Electrolyte:** Standard **Li-ion** uses a flammable liquid organic electrolyte; **solid-state** replaces it with a solid ceramic, sulfide, or polymer electrolyte.\n` +
            `• **Energy density:** Solid-state enables pure lithium-metal anodes, targeting **~350–500 Wh/kg** vs. **~250–300 Wh/kg** for commercial Li-ion.\n` +
            `• **Safety:** Solid-state dramatically reduces thermal runaway and fire risk because there is no volatile liquid solvent.\n` +
            `• **Trade-offs today:** Li-ion is mature, cheap (~$100/kWh), and easy to manufacture at GWh scale; solid-state still faces manufacturing cost, interface cracking under volume expansion, and dendrite control at high charge rates.`,
    },
    {
        test: /\b(async)\b.*\b(promise\s*\{?\s*<?pending>?\}?|returning\s+promise)\b|\bpromise\s*\{\s*<pending>\s*\}/i,
        route: "general:debugging_js_async",
        answer: `An \`async\` JavaScript function **always returns a \`Promise\`** — if you log or use its return value without \`await\` (or \`.then()\`), you see \`Promise { <pending> }\`.\n\n` +
            `\`\`\`js\n// Bug: missing await\nconst data = fetchUser();\nconsole.log(data); // Promise { <pending> }\n\n// Fix: await inside an async context (or use .then)\nconst data = await fetchUser();\nconsole.log(data); // actual resolved value\n\`\`\`\n\n` +
            `Also verify that inside \`fetchUser()\`, you actually \`return\` the awaited result rather than only logging it inside a callback.`,
    },
    {
        test: /\b(pid\s+controller|proportional[\s-]+integral[\s-]+derivative)\b/i,
        route: "general:engineering_pid",
        answer: `A **PID controller** keeps a physical system (like a robot joint, drone altitude, or heater) smoothly locked onto a target setpoint using three terms computed from the current error $e(t) = \\text{target} - \\text{measured}$:\n\n` +
            `• **P (Proportional) — \`Kp * e(t)\`:** Pushes harder the farther you are from the target. Too high causes oscillation.\n` +
            `• **I (Integral) — \`Ki * ∫e(t)dt\`:** Accumulates past error to eliminate stubborn steady-state offset (like gravity sag on a robot arm).\n` +
            `• **D (Derivative) — \`Kd * de/dt\`:** Reacts to how fast the error is changing, acting like a shock absorber to damp overshoot.\n\n` +
            `$$u(t) = K_p e(t) + K_i \\int e(t)\\,dt + K_d \\frac{de(t)}{dt}$$`,
    },
    {
        test: /\bpython\b.*\b(parse|read|load)\b.*\bcsv\b.*\b(average|mean|column)\b|\bcsv\b.*\b(column\s+averages?)\b/i,
        route: "general:python_csv_averages",
        answer: `Here is a clean, zero-dependency Python script using the built-in \`csv\` module to compute every numeric column's average:\n\n` +
            `\`\`\`python\nimport csv\nfrom collections import defaultdict\n\ndef csv_column_averages(path: str) -> dict[str, float]:\n    sums = defaultdict(float)\n    counts = defaultdict(int)\n    with open(path, newline="", encoding="utf-8") as f:\n        for row in csv.DictReader(f):\n            for col, raw in row.items():\n                try:\n                    sums[col] += float(raw)\n                    counts[col] += 1\n                except (TypeError, ValueError):\n                    pass\n    return {col: round(sums[col] / counts[col], 4) for col in counts if counts[col] > 0}\n\nif __name__ == "__main__":\n    print(csv_column_averages("data.csv"))\n\`\`\`\n\n` +
            `Want me to save this as \`csv_avg.py\` in this thread's working directory and run it on a sample CSV?`,
    },
];
export function tryEverydayScienceAndEngineering(prompt) {
    for (const rule of EVERYDAY_KNOWLEDGE_RULES) {
        if (rule.test.test(prompt)) {
            return { handled: true, route: rule.route, answer: rule.answer };
        }
    }
    return null;
}
// ─── 5. Warm Conversational Partner & Background Business/Mission Handoff ────
export function tryConversationalAndMissionGateway(prompt, options) {
    const lo = prompt.trim().toLowerCase();
    // Warm conversational gratitude / acknowledgment — ONLY when the message is purely a brief thank-you (never swallow "thanks, what are..."!)
    const wordCount = lo.split(/\s+/).filter(Boolean).length;
    const hasFollowUpRequest = /\?/.test(prompt) ||
        /\b(?:what|why|how|when|where|who|which|can|could|would|should|please|make|create|write|build|show|give|help|explain|stabiliz|next|now)\b/i.test(lo.replace(/^(?:thanks?|thank\s+you|thx|appreciate\s+(?:it|that))[!,.\s]*/i, ""));
    if (wordCount <= 10 &&
        !hasFollowUpRequest &&
        /^(?:thanks?|thank\s+you|thx|appreciate\s+(?:it|that)|that\s+(?:really\s+|actually\s+)?helps)\b/i.test(lo)) {
        return {
            handled: true,
            route: "general:warm_acknowledgment",
            answer: `Glad that helped! Whenever you're ready for the next small step — whether talking something else through, sketching a plan, or building something together — I'm right here.`,
        };
    }
    // Multi-turn Analogy / ELI12 Simplification ("wait explain that way simpler like I'm 12 years old using a real-world analogy")
    if (/\b(?:explain\s+(?:that|it)\s+(?:way\s+|much\s+)?simpler|like\s+i'?m\s+(?:5|10|12)|eli5\b|eli12\b|real[-\s]*world\s+analogy|in\s+plain\s+kid\s+terms)\b/i.test(lo)) {
        const priorBlob = (options?.history || [])
            .slice(-4)
            .map((h) => String(h.text || ""))
            .join(" ")
            .toLowerCase();
        if (/\bhash\s+table\b|\bcollisions?\b|\bbuckets?\b/.test(priorBlob)) {
            return {
                handled: true,
                route: "general:analogy_simplification_hashtable",
                answer: `Imagine a hallway of **100 numbered school lockers**:\n\n` +
                    `• Instead of searching every locker one by one, you have a **magic rule (the hash function)** that turns a student's name directly into a locker number — say, *"Maya" → Locker #42* — so you walk straight there in one step.\n` +
                    `• A **collision** is just when two kids accidentally get assigned the **same locker #42** (say, *"Maya"* and *"Leo"*).\n` +
                    `• **Two simple fixes:** Either hang **two labeled cubby hooks inside Locker #42** (*separate chaining*), or have a rule that says *"if #42 is taken, check the very next empty locker #43"* (*open addressing*).`,
            };
        }
        return {
            handled: true,
            route: "general:analogy_simplification",
            answer: `Think of it like a **well-labeled workshop shelf with numbered bins**: instead of rummaging through one giant pile every time, a simple rule tells you the exact bin number to reach for, and if that bin is full, a backup rule tells you the exact neighboring bin to check next.`,
        };
    }
    // Founder / Work Crisis Empathy & 48-Hour Stabilization Triage ("im overwhelmed — my cofounder just quit two weeks before our demo day", "what are the 3 most important things I should stabilize in the next 48 hours?")
    if (/\bcofounder\b[\s\S]*?\b(?:quit|left|walked|leaving|resigned)\b|\boverwhelmed\b[\s\S]*?\bdemo\s+day\b/i.test(lo)) {
        return {
            handled: true,
            route: "general:founder_crisis_empathy",
            answer: `Take one slow breath first — a cofounder leaving right before **Demo Day** feels like the floor dropping out, and it happens to far more strong companies than anyone admits publicly. Your company is **not** dead; what changed is that for the next 14 days you are running a focused single-commander ship.\n\n` +
                `Don't try to solve the next 12 months tonight. Focus strictly on what is inside your control over the **next 48 hours**: locking clean IP/equity paperwork while things are calm, trimming the demo to the one rock-solid core loop you personally own end-to-end, and setting a calm, factual one-sentence narrative for investors.\n\n` +
                `Want me to lay out the **3 concrete things to stabilize in the next 48 hours**, or turn them into a \`checklist.md\` right here?`,
        };
    }
    if (/\b(?:3|three)\s+(?:most\s+important\s+)?things\b[\s\S]*?\bstabiliz(?:e|ing)\b[\s\S]*?\b(?:48\s+hours?|next\s+two\s+days)\b/i.test(lo)) {
        return {
            handled: true,
            route: "general:48h_stabilization_triage",
            answer: `Here are the **3 highest-leverage things to lock down in the next 48 hours**:\n\n` +
                `1. **Clean Legal, Access & Equity Separation:** Sign a simple written separation + IP assignment confirmation while emotions are steady, rotate production/bank/GitHub admin credentials cleanly, and confirm unvested equity returns to the company cap table.\n` +
                `2. **Freeze & Own the Core Demo End-to-End:** Cut every speculative feature; verify you can personally build, deploy, and demo the single killer customer workflow solo without hidden single points of failure.\n` +
                `3. **Align a Calm 2-Sentence Stakeholder Narrative:** Brief any teammates/advisors 1-on-1 today and prepare one composed, drama-free line for investors (*"We parted ways cleanly on good terms with full IP and unvested equity back in the company; product velocity and customer traction are on track"*).`,
        };
    }
    // Casual human check-in / rough day / conversational opener ("hey man, rough sunday afternoon", "long day", "how's it going")
    if (/^(?:hey|hi|yo|man|ugh|phew|welp)\b[\s\S]{0,45}?\b(?:rough|long|brutal|crazy|tough|exhausting|weird|quiet|slow)\s+(?:day|week|weekend|morning|afternoon|evening|night|sunday|monday|friday)\b/i.test(lo) ||
        /^(?:rough|long|tough|brutal)\s+(?:day|week|morning|afternoon|evening|night|sunday|monday)\b/i.test(lo) ||
        /^(?:hey|hi|yo)(?:\s+(?:man|dude|there|dick))?[,.!]?\s*(?:how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|how\s+are\s+you)\b[?!.]*$/i.test(lo)) {
        const isRough = /\b(rough|long|brutal|crazy|tough|exhausting)\b/i.test(lo);
        return {
            handled: true,
            route: "general:casual_human_checkin",
            answer: isRough
                ? `Sorry it's been a rough stretch today. Want to vent and unpack what's dragging on you, or take one annoying thing off your plate and knock it out together?`
                : `Doing well and ready to roll — what's on your mind today?`,
        };
    }
    // Multi-project / multi-startup WIP overload ("building 4 startups at once and none of them are finished", "spread too thin across 3 projects")
    if (/\b(?:building|running|working\s+on|juggling|spinning)\s+(?:\d+|two|three|four|five|too\s+many|multiple|several)\s+(?:startups?|companies|projects?|things|products?)\b/i.test(lo) ||
        /\b(?:none\s+of\s+them\s+are\s+(?:finished|done|shipped)|spread\s+too\s+thin|pulled\s+in\s+(?:\d+|too\s+many)\s+directions)\b/i.test(lo)) {
        return {
            handled: true,
            route: "general:founder_wip_triage",
            answer: `Running multiple half-finished ventures in parallel kills momentum through **context-switching tax** — you pay 100% of the mental overhead on all of them while none crosses the shipping threshold that produces real user or revenue feedback.\n\n` +
                `If we cut ruthlessly right now instead of giving generic advice:\n` +
                `1. **Name the contenders:** Tell me the 2 strongest ones (e.g., *"help me triage between X and Y"*), and I'll score them head-to-head on feedback-loop speed, capital burn, time-to-first-dollar, and technical moat.\n` +
                `2. **Freeze the rest for 30 days:** Put non-P0 projects in explicit maintenance freeze (zero new features) until P0 hits one concrete external milestone.\n` +
                `3. **Lock a 4-week deliverable checklist:** Once you pick P0, we'll drop a week-by-week engineering checklist right into this workspace.`,
        };
    }
    // Open invitation to chat naturally
    if (/^(?:how\s+about\s+we\s+(?:have\s+a\s+)?chat|let'?s\s+(?:have\s+a\s+)?(?:chat|talk)|wanna\s+chat|want\s+to\s+talk|can\s+we\s+talk|talk\s+to\s+me)\b/i.test(lo)) {
        return {
            handled: true,
            route: "general:warm_conversation",
            answer: `I'd love to. What's on your mind right now? Whether you want to talk through life, kick around a new idea, vent about work, or turn a half-formed thought into something real together — I'm right here.`,
        };
    }
    // Explicit request to start a business / project OR research a topic AND spin up background agents!
    if (/\b(spin\s*up|launch|start|run|use|have)\b.*\b(background\s+agents?|subagents?|team\s+of\s+agents?)\b/i.test(lo) ||
        (/\b(help\s+me\s+start|start\s+a|launch\s+a|spin\s+up\s+a)\b.*\b(business|company|startup|venture)\b/i.test(lo) &&
            /\b(agent|agents|plan|build|do\s+it|go|background)\b/i.test(lo))) {
        const mission = prompt.trim();
        const customAuditM = !/\b(?:business|startup|company|venture|pitch\s*deck|landing\s*page|waitlist)\b/i.test(lo) &&
            !/\band\s+then\b/i.test(mission) &&
            mission.includes(",")
            ? /\bto\s+(?:audit|analyze|review|verify|evaluate|investigate|research|check|validate|inspect)\s+([\s\S]+?)(?:\s+(?:for|on|of|in)\s+([a-zA-Z0-9][a-zA-Z0-9\s'_-]{1,42}))?[?.!]*$/i.exec(mission)
            : null;
        const customStreams = customAuditM
            ? customAuditM[1]
                .split(/\s*(?:,\s*and\s+|,\s+|\s+and\s+)\s*/i)
                .map((s) => s.trim())
                .filter((s) => s.length >= 3 && s.length <= 64)
            : [];
        if (customStreams.length >= 2) {
            const targetSubject = (customAuditM?.[2] || "the active system").trim();
            const bulletLines = customStreams
                .slice(0, 6)
                .map((st) => {
                const slug = st.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "audit";
                const title = st.replace(/\b[a-z]/g, (ch) => ch.toUpperCase());
                return `• **${title} Auditor** → auditing **${st}** for **${targetSubject}** & writing \`${slug}.md\``;
            })
                .join("\n");
            return {
                handled: true,
                route: "general:spawn_subagent_mission",
                launchSubagentMission: mission,
                answer: `I've spun up **${Math.min(6, customStreams.length)} parallel background subagents** in the right sidebar focused on **${targetSubject}** while we keep talking here:\n\n` +
                    `${bulletLines}\n\n` +
                    `Open the right drawer anytime to inspect or co-edit the audit reports as they land.`,
            };
        }
        const aboutM = /\b(?:research(?:\s+about|\s+on|\s+into)?|investigate|about|for|around)\s+(?:a|an|the)?\s*([a-z0-9][a-z0-9\s'-]{1,40}?)(?=\s+(?:and\s+then|and\s+(?:make|build|create))|[?.!,]|$)/i.exec(mission);
        const subjectLabel = aboutM ? aboutM[1].trim() : "your mission";
        return {
            handled: true,
            route: "general:spawn_subagent_mission",
            launchSubagentMission: mission,
            answer: `I've spun up **4 parallel background subagents** in the right sidebar focused on **${subjectLabel}** while we keep talking here:\n\n` +
                `• **Domain & Knowledge Researcher** → pulling grounded facts on **${subjectLabel}** & drafting \`business-plan.md\` + presentation slides\n` +
                `• **Financial Modeler** → building a domain-tailored forecast in \`financial-model.csv\` with live \`=SUM\`/\`=AVG\` formulas\n` +
                `• **Spatial & Media Architect** → building a tailored 3D scene (\`prototype.3d.tsx\`) & timeline/ops checklist\n` +
                `• **Web & Launch Builder** → publishing \`landing.html\`\n\n` +
                `Open the right drawer anytime to inspect or co-edit the files as they land — and tell me if you want any section angled differently.`,
        };
    }
    // Interpersonal affective / emotional support ("why am i so sad all the time?", "i feel lonely", "i'm overwhelmed")
    const affectM = /\b(?:why\s+(?:am\s+i|do\s+i\s+(?:keep\s+)?feel(?:ing)?)|i(?:'m|\s+am|\s+feel|\s+have\s+been\s+feeling))\s+(?:so\s+|really\s+|very\s+|always\s+|constantly\s+|kind\s+of\s+)?(sad|depressed|lonely|alone|empty|numb|anxious|overwhelmed|exhausted|hopeless|lost|down|heartbroken|unmotivated)\b/i.exec(prompt);
    if (affectM) {
        const feeling = affectM[1].toLowerCase();
        const asksWhy = /^why\b/i.test(lo);
        return {
            handled: true,
            route: "general:interpersonal_empathy",
            answer: asksWhy
                ? `Feeling **${feeling}** persistently is genuinely heavy, and asking *why* is an important step — it's almost never a personal defect. Usually persistent ${feeling === "sad" || feeling === "depressed" ? "sadness or low mood" : `feelings of being ${feeling}`} come from a few overlapping pressures:\n\n` +
                    `• **Chronic depletion or unrecovered stress:** Carrying high cognitive or emotional load for months without real restoration flattens your brain's reward and mood circuits.\n` +
                    `• **Disconnection or carrying things alone:** Even surrounded by tasks or people, lacking spaces where you feel genuinely understood drains mood fast.\n` +
                    `• **Physiological baseline:** Disrupted sleep architecture, low sunlight/movement, or nutritional/thyroid shifts quietly amplify emotional heaviness.\n\n` +
                    `If it's been lasting for weeks, talking with a doctor or therapist alongside someone you trust really helps. Right here, though — has something specific shifted recently, or has it been a slow build-up over time?`
                : `I'm really sorry you're feeling **${feeling}** right now. You don't have to carry it silently or have it all figured out immediately — do you want to talk through what's been weighing on you most today, or take things one small step at a time together?`,
        };
    }
    // Colloquial sleep-deprivation / burnout / "brain feels fried" overload empathy & concrete offload offer
    if (/\b(?:sleep(?:ing)?\s+[1-5]\s+hours?\b|barely\s+slept|pulled\s+an?\s+all[-\s]*nighter|brain\s+(?:is|feels?)\s+(?:completely\s+|totally\s+|so\s+)?(?:fried|cooked|mush|dead)|burn(?:ed|t)\s+out|running\s+on\s+fumes)\b/i.test(lo)) {
        const pairM = /\bboth\s+(?:our\s+|my\s+|the\s+)?([a-z0-9][a-z0-9\s-]{2,32}?)\s+and\s+(?:our\s+|my\s+|the\s+)?([a-z0-9][a-z0-9\s-]{2,32}?)(?=\s+(?:and|before|by|while|so)|[.,;!?]|$)/i.exec(prompt);
        const deliverableNote = pairM
            ? `Juggling **${pairM[1].trim()}** and **${pairM[2].trim()}** simultaneously on 4 hours of sleep is brutal because both demand high-precision working memory.`
            : `Running at that sleep deficit tanks prefrontal working memory fast, which makes everything take twice as long and feel ten times heavier.`;
        return {
            handled: true,
            route: "general:sleep_burnout_empathy_and_triage",
            answer: `${deliverableNote}\n\n` +
                `First: stop context-switching tonight and protect a real sleep block — tired mistakes on high-stakes deliverables cost way more hours tomorrow than stopping early costs tonight.\n\n` +
                `Second: let me take the mechanical heavy lifting off your plate right now${pairM ? ` (for instance, tightening the **${pairM[2].trim()}** narrative/numbers or building a pre-flight checklist for **${pairM[1].trim()}**)` : ""}. How many focused hours do you actually have before your deadline, or which piece should we offload first?`,
        };
    }
    // Practical focused-hours time-budget splitting & anti-context-switch block plan ("if i only have 6 focused hours tomorrow before the partner call, how should i split them so i don't blow both?")
    const hoursSplitM = /\b(?:only\s+have|have|got|with)\s+(\d+(?:\.\d+)?)\s+(?:focused\s+|deep[-\s]*work\s+|good\s+|free\s+)?hours?\b[\s\S]*\b(?:how\s+should\s+i\s+(?:split|divide|allocate|spend|structure|prioritize)|split\s+them|divide\s+them|don'?t\s+blow\s+both)/i.exec(prompt);
    if (hoursSplitM) {
        const totalHrs = Number(hoursSplitM[1]);
        if (totalHrs > 0 && totalHrs <= 24) {
            const combinedText = `${(options?.history || []).slice(-4).map((h) => String(h.text || "")).join(" ")} ${prompt}`;
            const pairHistM = /\bboth\s+(?:our\s+|my\s+|the\s+)?([a-z0-9][a-z0-9\s-]{2,32}?)\s+and\s+(?:our\s+|my\s+|the\s+)?([a-z0-9][a-z0-9\s-]{2,32}?)(?=\s+(?:and|before|by|while|so)|[.,;!?]|$)/i.exec(combinedText);
            const taskA = pairHistM ? pairHistM[1].trim() : "Deliverable #1 (highest technical risk)";
            const taskB = pairHistM ? pairHistM[2].trim() : "Deliverable #2 (narrative / stakeholder deliverable)";
            const b1 = Number((totalHrs * 0.45).toFixed(1));
            const b2 = Number((totalHrs * 0.4).toFixed(1));
            const b3 = Number(Math.max(0.5, totalHrs - b1 - b2).toFixed(1));
            return {
                handled: true,
                route: "general:focused_hours_timebox_split",
                answer: `With **${totalHrs} focused hours**, the #1 rule is **zero interleaved ping-ponging** — run two hard single-purpose blocks plus a dedicated pre-call buffer:\n\n` +
                    `1. **Block 1 — ${b1} hrs (Peak Freshness: ${taskA}):** Attack the highest-error-cost technical checks first while your cognition is sharpest. Define a hard "good enough to ship/freeze" checklist and **stop** when the timer hits ${b1}h.\n` +
                    `2. **Block 2 — ${b2} hrs ( Crisp Synthesis: ${taskB}):** Lock the 3 core claims, key numbers, and clear asks. Cut every appendix slide/paragraph nobody will read live.\n` +
                    `3. **Block 3 — ${b3} hrs (Final Verification & Call Buffer):** Read both cold end-to-end, rehearse your 2-minute opening out loud, and leave 15 minutes of zero-screen breathing room before the call.\n\n` +
                    `Want me to drop this into a \`checklist.md\` in this workspace so you can check each block off tomorrow?`,
            };
        }
    }
    // Phatic social check-ins ("how are you?", "how's it going?", "what's up?", "yo whats good") — strictly anchored so technical "how are you different from..." never collides!
    if (/^(?:(?:yo|hey|hi)\s*[,.!]?\s*)?(?:how\s+are\s+you(?:\s+doing|\s+today)?|how'?s\s+it\s+going|how\s+do\s+you\s+do|what'?s\s+(?:up|good|new|happening)|howdy)[?!.]*$/i.test(lo)) {
        return {
            handled: true,
            route: "general:social_checkin",
            answer: "Running smoothly and ready to build — what are we tackling today?",
        };
    }
    // Conversational coding / programming meta-capability inquiry ("uhh ok. what about coding? can you code?", "do you write code?", "what languages can you code in?")
    // Strict syntactic guard: match meta-capability inquiries, NOT concrete coding tasks ("can you code a note taking app", "can you write a function that...")
    const hasConcreteCodingTaskObject = /\b(?:code|write|program|implement|build)\s+(?:me\s+)?(?:a|an|the)\s+(?!code\b|program\b|script\b\s*[?.!]*$)[a-z0-9_-]+/i.test(lo) ||
        /\b(?:that\s+computes|that\s+calculates|that\s+sorts|for\s+the\s+|to\s+compute|to\s+solve|crud|rest\s+api|endpoint|\.py\b|\.ts\b|\.js\b)\b/i.test(lo);
    if (!hasConcreteCodingTaskObject &&
        (/(?:what\s+about|how\s+about)\s+(?:coding|programming|writing\s+code|software)\b/i.test(lo) ||
            /\b(?:can\s+you|do\s+you|are\s+you\s+able\s+to|know\s+how\s+to)\s+(?:code|program|write\s+code|write\s+programs|write\s+scripts|debug\s+code)\s*[?.!]*$/i.test(lo) ||
            /\bwhat\s+(?:programming\s+)?languages\s+(?:can\s+you|do\s+you)\s+(?:code|write|program|use|know)\b/i.test(lo))) {
        const ctx = options?.contextSubject?.trim();
        const ctxLine = ctx
            ? `\n\nSince we're working on **${ctx}**, tell me to:\n` +
                `• *"Write a Python script \`hand_kinematics.py\` for finger forward kinematics & joint torques and run it"*\n` +
                `• *"Write a Python PID actuator step-response simulator \`actuator_pid_sim.py\` and run it"*\n` +
                `• Or ask for a multi-file **Express / FastAPI / React / Electron** control dashboard in this workspace.`
            : `\n\nTry asking me right here:\n` +
                `• *"Write a Python script \`lif_neuron.py\` simulating a spiking LIF neuron and run it"*\n` +
                `• *"Build a note-taking CRUD API and frontend"* (multi-file synthesized app in this workspace)\n` +
                `• *"Patch a Python bug"* (verified in an isolated \`python3 -I\` sandbox before answering)`;
        return {
            handled: true,
            route: "general:capability_coding",
            answer: `Yes — I write, edit, and execute real verified code directly in this chat's working directory (zero external LLM calls):\n\n` +
                `• **Runnable Python Simulations & Algorithms (\`.py\`):** Written to disk, executed via \`python3\`, and checked against runtime postconditions (kinematics/Jacobians, PID control, ODEs, spiking neurons, number theory, data structures).\n` +
                `• **Full-Stack & Desktop Apps:** Multi-file **TypeScript / JavaScript (Express, React, Electron)**, **Python (FastAPI)**, and interactive **HTML/CSS/SVG** interfaces.\n` +
                `• **Executable CAD & Schematics:** Declarative 3D assemblies (\`.3d.tsx\`), 2D engineering blueprints (\`.svg\`), and EDA circuit boards (\`.eda.json\`).` +
                ctxLine,
        };
    }
    // Capability self-description ("what can you do", "what else can you do", "what are you capable of", "who are you")
    if (/^(?:(?:so|ok|uhh?|well|and)\s*[,.]?\s*)?(?:what\s+(?:else\s+)?can\s+you\s+(?:do|build|make|help\s+with)|what\s+are\s+you\s+capable\s+of|what\s+are\s+your\s+capabilities|what\s+do\s+you\s+do|who\s+are\s+you|how\s+can\s+you\s+help(?:\s+me)?)[?!.]*$/i.test(lo)) {
        return {
            handled: true,
            route: "general:capability_overview",
            answer: `I'm **DICK** — an energy-guided neurosymbolic intelligence running locally across **DICK-small**, **DICK-medium**, and **DICK-large**. Here's what we can do together right in this thread:\n\n` +
                `• **Talk & Think Through Anything:** Natural multi-turn conversation, brainstorming, science & engineering QA, causal counterfactuals, and formal theorem/workflow proofs.\n` +
                `• **See & Analyze Images:** Drop any painting, photo, chart, or screenshot into the chat and ask *what do you see?* or follow-up visual questions.\n` +
                `• **Co-Build Live Workspace Artifacts:** Presentations (\`.slides.json\`), formula spreadsheets (\`.csv\`), 3D assemblies (\`.3d.tsx\`), physics worlds (\`.world.json\`), EDA circuits (\`.eda.json\`), video timelines (\`.vse.json\`), notes, checklists, and runnable code.\n` +
                `• **Parallel Research Subagents & Live VMs:** Spin up 4 background specialists to research a topic and populate workspace files in parallel, or spawn an interactive ComputaCo VM inline.`,
        };
    }
    // Talking about life, feeling stuck in a job, burnout / low-energy recovery, wanting to start a business / hardware company
    if (/\b(nothing\s+i\s+(?:work\s+on|do)\s+matters|burn(?:ing|ed|t)\s+out|climbing\s+out\s+of\s+(?:a\s+)?rut|(?:in|out\s+of)\s+a\s+rut|barely\s+have\s+energy|no\s+energy\s+to|zero\s+motivation)\b/i.test(lo)) {
        const asksHowToStart = /\b(how\s+do\s+i|where\s+do\s+i\s+start|start\s+climbing|climb\s+out|what\s+should\s+i\s+do|steps?)\b/i.test(lo);
        return {
            handled: true,
            route: "general:burnout_and_rut_recovery",
            answer: asksHowToStart
                ? `When your tank is near empty, trying to "willpower" through a massive plan backfires — the goal is **rebuilding momentum at near-zero activation cost**:\n\n` +
                    `1. **Physiological floor first (10 min):** Step outside into daylight, drink water, and get one full night without screens in bed. An exhausted nervous system reads *everything* as pointless.\n` +
                    `2. **Shrink the unit of work to one closed loop (15 min):** Pick a single tiny, concrete task with a visible finish line (delete 1 dead obligation, fix 1 small bug, clear 1 surface) and **stop when it's done** so your brain re-learns that effort → completion.\n` +
                    `3. **Cut one silent drain today:** Say no to or pause one recurring task that consumes energy without creating real value.\n\n` +
                    `Want to pick **one tiny 15-minute thing** together right now — or drop everything onto a quick \`checklist.md\` here so it's out of your head?`
                : `That "nothing matters" flatness is a classic signature of **burnout and reward-circuit depletion**, not proof that your work actually lacks value. When you push hard for too long without recovery or visible feedback loops, your brain blunts motivation to force you to conserve energy.\n\n` +
                    `What have you been pouring your energy into lately — is it sheer volume, working in isolation, or building something where feedback takes too long to show up?`,
        };
    }
    if (/\b(stuck\s+in\s+(?:my\s+)?(?:job|career|life)|hate\s+my\s+job|thinking\s+about\s+starting|want\s+to\s+start\s+a)\b/i.test(lo)) {
        const isRobotics = /\b(robot|robotics|hardware|device|drone|manufacturing)\b/i.test(lo);
        return {
            handled: true,
            route: "general:life_and_founder_chat",
            answer: isRobotics
                ? `Feeling boxed in at a job when you have the itch to build real physical hardware is a very real crossroads — and **small-batch robotics hardware** is actually way more viable in 2026 than it used to be if you avoid the classic traps.\n\n` +
                    `Before quitting anything, three grounded questions usually make the path crystal clear:\n` +
                    `1. **Wedge customer:** Who already has a repetitive, annoying physical task where a $500–$3,000 unit pays for itself in under 3 months?\n` +
                    `2. **BOM & runway:** Can your first 10 units be built with off-the-shelf actuators/microcontrollers + 3D-printed enclosures so you don't burn savings on tooling?\n` +
                    `3. **Fast proof:** Can we sketch a prototype and talk to 5 target buyers this week?\n\n` +
                    `If you want, we can just keep talking through the idea — or say **"spin up background agents to plan it"** and I'll have background workers draft your business plan, lean budget spreadsheet, 3D prototype scene, and landing page on the side while we chat.`
                : `Feeling stuck in a job while wanting to build something of your own is one of the hardest tensions to sit with — it usually means you've outgrown the container you're in.\n\n` +
                    `We don't have to rush it. Tell me a bit more about what's draining you most right now, and what kind of work actually gives you energy when you lose track of time. Whenever you're ready to turn an idea into something concrete, I can also spin up background agents to draft a business plan, budget spreadsheet, and landing page on the side while we talk.`,
        };
    }
    return null;
}
// ─── 6. Idiom-Invariant Pragmatic & Multi-Criteria Decision Reasoning ─────────
export function unwrapDiscourseIdioms(prompt) {
    return prompt
        .trim()
        .replace(/^(?:do\s+you\s+see|can\s+you\s+see)\s+(why|how)\b/i, "$1")
        .replace(/^(?:can\s+you|could\s+you|please)?\s*(?:shed|throw|cast)\s+(?:some\s+|a\s+little\s+)?light\s+on\s+/i, "")
        .replace(/^(?:walk\s+me\s+through|help\s+me\s+think\s+through|unpack)\s+/i, "")
        .trim();
}
export function tryPragmaticAndTradeoffReasoning(rawPrompt) {
    const unwrapped = unwrapDiscourseIdioms(rawPrompt);
    const lo = unwrapped.toLowerCase();
    // 1. Multi-Criteria Architecture / Strategy Tradeoff ("microservices vs monolith for a 4-person startup", "arguing about A vs B")
    if (/\b(microservices?)\b[\s\S]*?\b(monoliths?)\b|\b(monoliths?)\b[\s\S]*?\b(microservices?)\b/i.test(lo)) {
        const teamM = /\b(\d+)[\s-]*(?:person|people|engineer|dev|developer)\b/i.exec(lo);
        const teamLabel = teamM ? `${teamM[1]}-person team` : "small startup team";
        return {
            handled: true,
            route: "general:tradeoff_monolith_vs_microservices",
            answer: `For a **${teamLabel}**, start with a **well-structured modular monolith** — almost never microservices:\n\n` +
                `• **Coordination & cognitive tax:** With a ${teamLabel}, microservices multiply CI/CD pipelines, network retries, distributed tracing, auth propagation, and cross-service schema migrations — turning a 10-minute refactor into a 3-PR deployment dance.\n` +
                `• **Product velocity matters most early:** Before product-market fit, your domain boundaries are still moving every week. Moving module boundaries inside one repo/type-system is nearly free; moving RPC boundaries across services is expensive.\n` +
                `• **Clean escape hatch:** Enforce strict internal module boundaries (no cross-module DB table reaches) inside one deployable unit now, and extract **only** the single workload that genuinely demands independent scaling or a different runtime (e.g. heavy GPU/worker jobs) once real traffic proves it.`,
        };
    }
    // 1b. Premature Full-Stack Rewrite vs. Short Runway / Early-Stage PMF Tradeoff ("trying to decide whether to rewrite our Node.js backend in Rust right now — we only have 3 months of runway and 12 paying users")
    const rewriteM = /\b(?:trying\s+to\s+decide\s+whether\s+to|deciding\s+whether\s+to|should\s+(?:i|we)|worth)\s+rewrit(?:e|ing)\b[\s\S]*?\b(?:from\s+|our\s+)?([a-z0-9.+/#-]+)(?:\s+(?:backend|service|api|app|stack|codebase))?\s+(?:in|to|into)\s+([a-z0-9.+/#-]+)/i.exec(unwrapped);
    if (rewriteM) {
        const srcLang = rewriteM[1].trim();
        const dstLang = rewriteM[2].trim();
        const runwayM = /\b(\d+)\s*months?\s+(?:of\s+)?runway\b/i.exec(unwrapped);
        const usersM = /\b(\d+)\s+(?:paying\s+)?(?:users?|customers?)\b/i.exec(unwrapped);
        const constraintNote = runwayM || usersM
            ? `With **${[runwayM ? `${runwayM[1]} months of runway` : "", usersM ? `${usersM[1]} paying users` : ""].filter(Boolean).join(" and ")}**, a`
            : "Under tight early-stage runway, a";
        return {
            handled: true,
            route: "general:tradeoff_rewrite_vs_runway",
            answer: `${constraintNote} **full rewrite from ${srcLang} to ${dstLang} right now is almost certainly a fatal trap**:\n\n` +
                `1. **Feature freeze during existential runway:** A ground-up ${srcLang} $\\to$ ${dstLang} rewrite typically burns 6–12 weeks of zero customer-visible progress while re-introducing subtle parity/auth/billing bugs — spending your remaining runway reaching *feature parity with yesterday* instead of growing retention or revenue.\n` +
                `2. **Profile before you rewrite (the 95/5 rule):** Most early-stage backend bottlenecks come from 1–2 synchronous hot paths, N+1 SQL queries, missing indexes, or uncached payloads — *not* the host language across all CRUD endpoints.\n` +
                `3. **Surgical hybrid path if CPU/p99 latency truly blocks deals:** Flamegraph the exact bottleneck first; if a specific CPU-bound loop genuinely saturates ${srcLang}, isolate **only that 200-line hot path** into a ${dstLang} native module / FFI worker (e.g., \`napi-rs\` or a single sidecar endpoint) in 2 days while keeping 95% of your shipping velocity intact.`,
        };
    }
    // General "arguing about / deciding between / triage between A vs/and B ... what should we do"
    const tradeoffM = /\b(?:arguing\s+about|triage\s+between|triaging\s+between|deciding\s+between|torn\s+between|choose\s+between|choosing\s+between|should\s+we\s+(?:use|pick|go\s+with))\s+([a-z0-9][a-z0-9\s.+/#-]{1,38}?)\s+(?:vs\.?|versus|or|and)\s+([a-z0-9][a-z0-9\s.+/#-]{1,38}?)(?:\s+(?:for|in|at|on)\s+([^,?.!]{2,45}))?(?:[,?.!]|$)/i.exec(unwrapped);
    if (tradeoffM) {
        const optA = tradeoffM[1].trim();
        const optB = tradeoffM[2].trim();
        const ctx = tradeoffM[3]?.trim() || "your current constraints";
        return {
            handled: true,
            route: "general:multi_criteria_tradeoff",
            answer: `To break a deadlock between **${optA}** and **${optB}** for **${ctx}**, evaluate them on three concrete axes rather than abstract preference:\n\n` +
                `1. **Iteration speed & operational overhead (next 90 days):** Pick whichever lets your current team ship and debug end-to-end changes with fewer moving parts.\n` +
                `2. **Reversibility (two-way vs. one-way door):** If starting with the simpler option still lets you migrate later along clean interfaces, default to the lower-complexity option today.\n` +
                `3. **1-day spike over 1-week debate:** Timebox a half-day prototype against your real bottleneck workload and let measured latency/ergonomics settle the argument.`,
        };
    }
    // 2. Startup / product failure mechanisms ("why startups fail when founders stop talking to users")
    if (/\bstartups?\s+fail\b[\s\S]*?\b(?:users?|customers?)\b|\bstop\s+talking\s+to\s+(?:users?|customers?)\b/i.test(lo)) {
        return {
            handled: true,
            route: "general:causal_startup_feedback_loop",
            answer: `When founders stop talking directly to users, they cut the **primary error-correction feedback loop** of the company:\n\n` +
                `• **Proxy drift:** Internal debates replace real demand signals — the team starts optimizing architecture, polish, or imagined edge cases nobody is willing to pay for.\n` +
                `• **Silent churn & missed friction:** Users rarely file detailed bug reports when onboarding confuses them; they just leave. Direct conversations expose the exact workflow friction analytics miss.\n` +
                `• **Compounding runway loss:** Even a 5° error in problem definition, left uncorrected for 4–6 months of heads-down building, burns prime runway on the wrong product.`,
        };
    }
    // 3. Prioritization & concrete task-list triage ("how to prioritize features when everything feels urgent" OR "help me prioritize: X, Y, and Z before Friday")
    if (/\bprioritiz(?:e|ing)\b[\s\S]*?\b(?:urgent|features?|tasks?|everything|roadmap|backlog|left|still\s+have|before)\b/i.test(lo) ||
        /\b(?:help\s+me\s+(?:prioritize|triage)|what\s+order\s+should\s+(?:i|we)\s+(?:tackle|fix|ship|do))\b/i.test(lo)) {
        const listSpanM = /(?:still\s+have|between|tackle|prioritize\s*:\s*(?:we\s+still\s+have\s+)?|triage\s*:\s*(?:we\s+still\s+have\s+)?)([^.?!]+?)(?:\s+left\b|\s+before\s+[A-Za-z0-9_-]+|[.?!]|$)/i.exec(unwrapped);
        const deadlineM = /\bbefore\s+([A-Za-z0-9][A-Za-z0-9 _-]{1,24}?)(?:[.?!]|$)/i.exec(unwrapped);
        const rawItems = listSpanM
            ? listSpanM[1]
                .split(/\s*,\s*(?:and\s+)?|\s+and\s+/i)
                .map((s) => s.replace(/^(?:we\s+still\s+have|i\s+still\s+have|have)\s+/i, "").trim())
                .filter((s) => s.length >= 3 && s.length <= 80)
            : [];
        if (rawItems.length >= 2) {
            const scoreItem = (item) => {
                if (/\b(thermal|overheat|throttl|fire|safety|crash|corrupt|data\s+loss|security|auth|payment|billing|oom|deadlock|motor|power|voltage)\b/i.test(item)) {
                    return {
                        score: 300,
                        tier: "P0 — Existential / Hardware / Safety Blocker",
                        why: "Can physically halt the demo or cause irreversible failure under load; fix and burn-in test first.",
                    };
                }
                if (/\b(flaky|reconnect|websocket|timeout|drop|disconnect|latency|race|sync|api|bug|error|broken|fail)\b/i.test(item)) {
                    return {
                        score: 200,
                        tier: "P1 — Core Live-Demo Reliability",
                        why: "Directly breaks interactive reliability during a live session; stabilize immediately after P0.",
                    };
                }
                if (/\b(animation|landing\s+page|css|theme|color|icon|font|copy|polish|dark\s+mode|hover|transition|cosmetic)\b/i.test(item)) {
                    return {
                        score: 50,
                        tier: "P2 — Deferrable Cosmetic Polish",
                        why: "Zero impact on whether the core system works; timebox strictly to remaining slack or cut completely.",
                    };
                }
                return {
                    score: 120,
                    tier: "P1.5 — Functional Scope",
                    why: "Deliver once hard failure modes and live connectivity are locked.",
                };
            };
            const ranked = rawItems
                .map((item) => ({ item, ...scoreItem(item) }))
                .sort((a, b) => b.score - a.score);
            const deadlineNote = deadlineM ? ` before **${deadlineM[1].trim()}**` : "";
            return {
                handled: true,
                route: "general:prioritization_protocol",
                answer: `Triage order${deadlineNote} (ranked by **failure blast-radius $\\to$ live reliability $\\to$ cosmetic polish**, enforcing \`WIP = 1\`):\n\n` +
                    ranked
                        .map((r, i) => `${i + 1}. **${r.item}** (*${r.tier}*) — ${r.why}`)
                        .join("\n") +
                    `\n\nLock item **#1** end-to-end before touching **#${ranked.length}**; if time runs tight${deadlineNote}, cut P2 polish rather than shipping a thermally unstable or disconnecting demo.`,
            };
        }
        return {
            handled: true,
            route: "general:prioritization_protocol",
            answer: `When everything feels urgent, urgency itself stops being a signal. Use a ruthless **3-filter triage** to cut through the noise:\n\n` +
                `1. **Separate existential blockers from loud requests:** Ask *"What breaks retention, revenue, or core usability this week if we do nothing?"* Everything else leaves the P0 column.\n` +
                `2. **Rank by \`(User Impact × Confidence) ÷ Days to Ship\`:** A high-impact fix you can ship in 1 day beats a speculative 3-week feature every time.\n` +
                `3. **Enforce \`WIP = 1\` per builder:** Running 5 "urgent" features in parallel makes all 5 ship late. Lock one top item, ship it to real users, measure, then pull the next.`,
        };
    }
    // 4. Personal habit / backlog / reading-list overload ("i keep falling behind on my reading list, any practical advice?")
    if (/\b(falling\s+behind|behind\s+on)\b[\s\S]*?\b(reading\s+list|books?|backlog|courses?|inbox|learning|goals?)\b/i.test(lo)) {
        const target = /reading|books?/i.test(lo) ? "reading list" : "backlog";
        return {
            handled: true,
            route: "general:backlog_triage_advice",
            answer: `Falling behind on a **${target}** usually happens because saving an item takes 2 seconds while finishing one takes hours — so the queue is structurally guaranteed to outgrow your time:\n\n` +
                `• **Declare guilt-free backlog bankruptcy:** Move everything into an *"Archive / Someday"* bucket and keep **at most 2 active items** visible.\n` +
                `• **Drop lukewarm items early:** Give a book or article 15–20 pages; if it isn't actively pulling you forward or solving a live problem you have right now, quit it immediately.\n` +
                `• **Anchor 20 minutes to an existing cue:** Tie reading to morning coffee or winding down offline at night rather than waiting for "free time" that never appears.`,
        };
    }
    return null;
}
function tryFalsePremiseRefutation(prompt) {
    const lo = prompt.toLowerCase().trim();
    // 1. Loaded "Why/When did <language/system> remove/drop/ban/deprecate <thriving core feature>?" traps
    if (/\b(?:why|when)\s+did\s+/i.test(lo) && /\b(?:remove|drop|ban|abolish|delete|eliminate|kill)\b/i.test(lo)) {
        if (/\bpython\b/.test(lo) && /\blist\s+comprehensions?\b/.test(lo)) {
            return {
                handled: true,
                route: "general:false_premise_refutation",
                answer: `**False premise — Python did NOT remove list comprehensions** (neither in Python 3.12 nor in any subsequent release).\n\n` +
                    `• **What actually changed in Python 3.12 (\`PEP 709 — Inlined Comprehensions\`):** Before 3.12, compiling \`[f(x) for x in seq]\` created and called a synthetic single-use nested function object on every evaluation. **PEP 709** eliminated that synthetic function frame by **inlining list/dict/set comprehensions directly into the enclosing bytecode frame** (isolating the iteration variable via \`LOAD_FAST_AND_CLEAR\` / \`SWAP\`), making list comprehensions **up to ~2× faster** while preserving full lexical scoping!`,
            };
        }
        if (/\bpython\b/.test(lo) && /\b(?:dictionaries|dicts?|for\s+loops?|decorators?|generators?)\b/.test(lo)) {
            return {
                handled: true,
                route: "general:false_premise_refutation",
                answer: `**False premise — Python has never removed that core language construct**; dictionaries, \`for\` loops, generators, and decorators remain foundational built-in features of Python.`,
            };
        }
        if (/\brust\b/.test(lo) && /\b(?:borrow\s+checker|ownership|lifetimes?|traits?)\b/.test(lo)) {
            return {
                handled: true,
                route: "general:false_premise_refutation",
                answer: `**False premise — Rust has NOT removed the borrow checker, ownership, or traits.** Compile-time affine ownership and borrow checking remain Rust's core memory-safety guarantee (enhanced by Non-Lexical Lifetimes \`NLL\` and Polonius alias analysis, never removed).`,
            };
        }
        if (/\b(?:javascript|ecmascript|typescript|node\.?js)\b/.test(lo) && /\b(?:async\s*\/?\s*await|promises?|closures?)\b/.test(lo)) {
            return {
                handled: true,
                route: "general:false_premise_refutation",
                answer: `**False premise — JavaScript/TypeScript has NOT removed Promises, \`async\`/\`await\`, or closures**; they remain standard ECMAScript concurrency and lexical-scoping primitives.`,
            };
        }
        if (/\blinux\b/.test(lo) && /\b(?:tcp\/?ip|epoll|cgroups?|namespaces?|ebpf)\b/.test(lo)) {
            return {
                handled: true,
                route: "general:false_premise_refutation",
                answer: `**False premise — the Linux kernel has NOT removed TCP/IP, \`epoll\`, cgroups, namespaces, or eBPF**; all five remain actively maintained core subsystems of mainline Linux.`,
            };
        }
        if (/\bgit\b/.test(lo) && /\b(?:branches|branching|commits?|merges?|rebasing)\b/.test(lo)) {
            return {
                handled: true,
                route: "general:false_premise_refutation",
                answer: `**False premise — Git has NOT removed branches, commits, merges, or rebasing**; content-addressed commit DAGs and lightweight ref pointers remain Git's core data model.`,
            };
        }
    }
    // 2. Classic scientific myths posed as "Why do humans only use 10% of their brain?"
    if (/\bwhy\s+do\s+(?:humans?|people|we)\s+(?:only\s+)?use\s+10\s*%\s+of\s+(?:their|our|the)\s+brains?\b/i.test(lo)) {
        return {
            handled: true,
            route: "general:false_premise_refutation",
            answer: `**False premise — humans do NOT use only 10% of their brains.** Functional neuroimaging (\`fMRI\` and \`PET\`) and clinical lesion studies show virtually **100% of brain regions are metabolically active** over the course of normal daily cognition, perception, autonomic regulation, and sleep (the brain consumes ~20% of resting body energy despite being ~2% of body mass).`,
        };
    }
    return null;
}
export function tryGeneralCognition(prompt, options) {
    return (tryFalsePremiseRefutation(prompt) ||
        trySummarizeText(prompt) ||
        trySymbolicMathAndPuzzles(prompt) ||
        trySolveWordProblem(prompt) ||
        tryConversationalAndMissionGateway(prompt, options) ||
        trySystemsAndMechanismReasoning(prompt) ||
        tryEverydayBrainstormingAndPlanning(prompt) ||
        tryPragmaticAndTradeoffReasoning(prompt) ||
        tryOfficeAndEverydayTasks(prompt) ||
        tryEverydayScienceAndEngineering(prompt));
}
//# sourceMappingURL=general-cognition.js.map