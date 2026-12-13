/**
 * Foundational Symbolic Knowledge Base, Compositional Code Synthesizer,
 * Number/String/Logic Primitives, and Syllogism Deduction Engine.
 *
 * 100% local, deterministic, zero external LLM calls — designed so DICK-small/medium/large
 * can answer everyday basic knowledge, synthesize clean code across languages, perform
 * text/number/encoding transformations, and run forward-chaining logical deduction.
 */
// ─── 1. Expanded Basic Knowledge Graph Seed ──────────────────────────────────
export const EXTENDED_CONCEPTS = [
    // More Colors & Optics
    { id: "color:pink", name: "pink", category: "color", definition: "Pink is a pale tint of red (RGB (255, 192, 203)), formed by blending red light with white.", properties: { rgb: "(255, 192, 203)", hex: "#FFC0CB" } },
    { id: "color:brown", name: "brown", category: "color", definition: "Brown is a dark composite color produced by low-luminance orange or red-yellow light (RGB (139, 69, 19)).", properties: { rgb: "(139, 69, 19)" } },
    { id: "color:gray", name: "gray", aliases: ["grey"], category: "color", definition: "Gray is an achromatic neutral color between black and white with equal red, green, and blue intensity.", properties: { rgb: "(128, 128, 128)" } },
    { id: "color:cyan", name: "cyan", aliases: ["aqua", "teal"], category: "color", definition: "Cyan is a greenish-blue color (~490–520 nm, RGB (0, 255, 255)), formed additively from green and blue light and complementary to red.", properties: { rgb: "(0, 255, 255)", hex: "#00FFFF" } },
    { id: "color:magenta", name: "magenta", category: "color", definition: "Magenta is a purplish-red extraspectral color (RGB (255, 0, 255)) produced by mixing red and blue light, complementary to green.", properties: { rgb: "(255, 0, 255)", hex: "#FF00FF" } },
    { id: "sci:rainbow", name: "rainbow", category: "physics", definition: "A rainbow is an optical spectrum (red, orange, yellow, green, blue, indigo, violet) created when sunlight refracts, reflects internally, and disperses through water droplets." },
    // Physics & Astronomy
    { id: "sci:atom", name: "atom", aliases: ["atoms"], category: "physics", definition: "An atom is the basic unit of a chemical element, consisting of a dense nucleus of positively charged protons and neutral neutrons surrounded by negatively charged electrons." },
    { id: "sci:electron", name: "electron", category: "physics", definition: "An electron is a negatively charged subatomic lepton (charge -1.602e-19 C, mass 9.109e-31 kg) that orbits atomic nuclei and carries electric current." },
    { id: "sci:proton", name: "proton", category: "physics", definition: "A proton is a positively charged subatomic particle in an atomic nucleus; the number of protons (atomic number Z) defines the element." },
    { id: "sci:neutron", name: "neutron", category: "physics", definition: "A neutron is an electrically neutral subatomic particle in the atomic nucleus that stabilizes isotopes via the strong nuclear force." },
    { id: "sci:electricity", name: "electricity", category: "physics", definition: "Electricity is the set of physical phenomena associated with electric charge and its flow (current I = V/R, power P = V·I)." },
    { id: "sci:magnetism", name: "magnetism", category: "physics", definition: "Magnetism is the physical force exerted by moving electric charges and intrinsic magnetic moments, unified with electricity by Maxwell's equations." },
    { id: "sci:quantum", name: "quantum mechanics", aliases: ["quantum", "quantum physics"], category: "physics", definition: "Quantum mechanics describes physical systems at atomic and subatomic scales where energy, momentum, and angular momentum are quantized and states evolve via wavefunctions (Schrödinger equation)." },
    { id: "sci:relativity", name: "relativity", aliases: ["general relativity", "special relativity"], category: "physics", definition: "Einstein's theory of relativity establishes that the speed of light c is invariant for all observers (special relativity, E = mc²) and that gravity is spacetime curvature caused by mass-energy (general relativity)." },
    { id: "sci:entropy", name: "entropy", aliases: ["thermodynamics"], category: "physics", definition: "Entropy measures the number of microscopic configurations consistent with a macroscopic state (S = k_B ln Ω). The Second Law of Thermodynamics states total entropy of an isolated system never decreases." },
    { id: "sci:sound", name: "sound", category: "physics", definition: "Sound is a mechanical longitudinal pressure wave propagating through a medium (~343 m/s in dry air at 20 °C)." },
    { id: "sci:sun", name: "sun", aliases: ["the sun"], category: "astronomy", definition: "The Sun is a G-type main-sequence star at the center of our Solar System (~149.6 million km from Earth), fusing hydrogen into helium in its core." },
    { id: "sci:solarsystem", name: "solar system", aliases: ["planets", "how many planets", "how many planets are in the solar system"], category: "astronomy", definition: "The Solar System has 8 recognized planets orbiting the Sun: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune." },
    { id: "sci:moon", name: "moon", aliases: ["the moon"], category: "astronomy", definition: "The Moon is Earth's sole natural satellite (~384,400 km away, orbital period 27.3 days), driving ocean tides through its gravitational pull." },
    { id: "sci:mars", name: "mars", category: "astronomy", definition: "Mars is the fourth planet from the Sun, known as the Red Planet due to iron oxide dust on its surface, with a thin CO₂ atmosphere and ~0.38g surface gravity." },
    { id: "sci:blackhole", name: "black hole", aliases: ["black holes"], category: "astronomy", definition: "A black hole is a region of spacetime where gravity is so strong that nothing—not even light—can escape beyond its event horizon (Schwarzschild radius r_s = 2GM/c²)." },
    { id: "sci:speedoflight", name: "speed of light", aliases: ["c"], category: "physics", definition: "The speed of light in vacuum is exactly c = 299,792,458 meters per second (~3 × 10⁸ m/s, or ~186,282 miles per second)." },
    // Chemistry & Biology
    { id: "chem:oxygen", name: "oxygen", aliases: ["o2"], category: "chemistry", definition: "Oxygen (O, atomic number 8) is a reactive nonmetal making up ~21% of Earth's atmosphere (as O₂) and essential for aerobic cellular respiration." },
    { id: "chem:hydrogen", name: "hydrogen", aliases: ["h2"], category: "chemistry", definition: "Hydrogen (H, atomic number 1) is the lightest and most abundant chemical element in the universe, consisting of one proton and one electron." },
    { id: "chem:carbon", name: "carbon", category: "chemistry", definition: "Carbon (C, atomic number 6) is a tetravalent nonmetal forming four covalent bonds, serving as the chemical backbone of organic chemistry and life." },
    { id: "chem:co2", name: "carbon dioxide", aliases: ["co2"], category: "chemistry", definition: "Carbon dioxide (CO₂) is a colorless gas produced by respiration and combustion and consumed by plants during photosynthesis." },
    { id: "chem:salt", name: "salt", aliases: ["nacl", "sodium chloride"], category: "chemistry", definition: "Table salt is sodium chloride (NaCl), an ionic crystalline compound composed of Na⁺ and Cl⁻ ions." },
    { id: "bio:photosynthesis", name: "photosynthesis", aliases: ["how does photosynthesis work"], category: "biology", definition: "Photosynthesis is the process by which plants, algae, and cyanobacteria use sunlight to convert CO₂ and H₂O into glucose and O₂: 6CO₂ + 6H₂O + light → C₆H₁₂O₆ + 6O₂." },
    { id: "bio:cell", name: "cell", aliases: ["cells"], category: "biology", definition: "A cell is the fundamental structural and functional unit of all living organisms, bounded by a lipid membrane and containing genetic material and metabolic machinery." },
    { id: "bio:evolution", name: "evolution", aliases: ["natural selection"], category: "biology", definition: "Evolution is the change in heritable traits of biological populations over generations, driven primarily by variation, heredity, and natural selection." },
    { id: "bio:brain", name: "brain", aliases: ["human brain"], category: "biology", definition: "The human brain is the central organ of the nervous system, containing ~86 billion neurons connected by trillions of synapses for perception, memory, motor control, and cognition." },
    { id: "bio:neuron", name: "neuron", aliases: ["neurons"], category: "biology", definition: "A neuron is an electrically excitable nerve cell that receives inputs via dendrites, integrates membrane potential, and transmits action potentials along an axon to synapses." },
    { id: "bio:virus", name: "virus", category: "biology", definition: "A virus is a microscopic infectious agent consisting of DNA or RNA inside a protein coat (capsid) that replicates only inside living host cells." },
    { id: "bio:bacteria", name: "bacteria", category: "biology", definition: "Bacteria are single-celled prokaryotic microorganisms lacking a membrane-bound nucleus, thriving across nearly every habitat on Earth." },
    // Math
    { id: "math:prime", name: "prime number", aliases: ["prime", "primes"], category: "mathematics", definition: "A prime number is an integer greater than 1 whose only positive divisors are 1 and itself (e.g. 2, 3, 5, 7, 11, 13, 17, 19, 23...)." },
    { id: "math:fibonacci", name: "fibonacci", aliases: ["fibonacci sequence"], category: "mathematics", definition: "The Fibonacci sequence starts with 0, 1 and each subsequent number is the sum of the previous two: F(n) = F(n-1) + F(n-2) → 0, 1, 1, 2, 3, 5, 8, 13, 21, 34..." },
    { id: "math:pythagoras", name: "pythagorean theorem", aliases: ["pythagoras"], category: "mathematics", definition: "In a right triangle with legs a, b and hypotenuse c: a² + b² = c²." },
    { id: "math:calculus", name: "calculus", category: "mathematics", definition: "Calculus is the mathematical study of continuous change, built on derivatives (instantaneous rates of change) and integrals (accumulated quantities / areas)." },
    { id: "math:matrix", name: "matrix", aliases: ["matrices"], category: "mathematics", definition: "A matrix is a rectangular array of numbers representing a linear transformation between vector spaces." },
    { id: "math:vector", name: "vector", aliases: ["vectors"], category: "mathematics", definition: "A vector is an ordered tuple of numbers with magnitude and direction, supporting addition, scalar multiplication, and inner (dot) products." },
    { id: "math:probability", name: "probability", category: "mathematics", definition: "Probability quantifies the likelihood of an event on [0, 1], obeying Kolmogorov's axioms and Bayes' theorem: P(A|B) = P(B|A)P(A) / P(B)." },
    { id: "math:binary", name: "binary", category: "computer_science", definition: "Binary is the base-2 numeral system using only digits 0 and 1, forming the foundational representation of digital logic and computer memory." },
    // Computer Science, Engineering & AI
    { id: "cs:algorithm", name: "algorithm", aliases: ["algorithms"], category: "computer_science", definition: "An algorithm is a finite, well-defined sequence of instructions that transforms an input into an output to solve a computational problem." },
    { id: "cs:cpu", name: "cpu", aliases: ["processor"], category: "computer_science", definition: "A CPU (Central Processing Unit) executes machine instructions via fetch-decode-execute cycles using registers, ALU, control unit, and multi-level caches." },
    { id: "cs:gpu", name: "gpu", category: "computer_science", definition: "A GPU (Graphics Processing Unit) is a massively parallel processor optimized for SIMD matrix and tensor operations used in rendering and machine learning." },
    { id: "cs:ram", name: "ram", aliases: ["memory"], category: "computer_science", definition: "RAM (Random Access Memory) is fast volatile working memory that stores active programs and data with near-constant access latency." },
    { id: "cs:http", name: "http", aliases: ["https"], category: "computer_science", definition: "HTTP (Hypertext Transfer Protocol) is the stateless request-response application protocol of the Web (GET, POST, PUT, PATCH, DELETE); HTTPS encrypts it over TLS." },
    { id: "cs:dns", name: "dns", category: "computer_science", definition: "DNS (Domain Name System) is the hierarchical distributed directory that translates human-readable hostnames like computaco.ai into IP addresses." },
    { id: "cs:api", name: "api", aliases: ["rest api"], category: "computer_science", definition: "An API (Application Programming Interface) is a formal contract of endpoints, types, or functions through which software components communicate." },
    { id: "cs:sql", name: "sql", category: "computer_science", definition: "SQL (Structured Query Language) is the declarative language for querying and mutating relational databases (SELECT, INSERT, UPDATE, JOIN, GROUP BY)." },
    { id: "cs:git", name: "git", category: "computer_science", definition: "Git is a distributed version-control system that tracks file snapshots as a content-addressed DAG of commits, branches, and merges." },
    { id: "cs:linux", name: "linux", category: "computer_science", definition: "Linux is an open-source Unix-like operating system kernel powering servers, containers, cloud VMs, embedded devices, and Android." },
    { id: "cs:docker", name: "docker", aliases: ["container", "containers"], category: "computer_science", definition: "Docker packages applications and their dependencies into isolated, reproducible Linux containers sharing the host kernel via namespaces and cgroups." },
    { id: "cs:vm", name: "virtual machine", aliases: ["vm", "vms"], category: "computer_science", definition: "A virtual machine (VM) emulates a complete computer system with isolated CPU, memory, filesystem, and network. ComputaCo boots deterministic VMs on demand via /v1/environments." },
    { id: "cs:javascript", name: "javascript", aliases: ["js"], category: "programming", definition: "JavaScript is the dynamic, event-driven programming language of web browsers and Node.js/edge runtimes." },
    { id: "cs:rust", name: "rust", category: "programming", definition: "Rust is a systems programming language guaranteeing memory safety and data-race freedom at compile time via ownership and borrow checking without a garbage collector." },
    { id: "cs:go", name: "go", aliases: ["golang"], category: "programming", definition: "Go (Golang) is a statically typed, compiled language designed at Google for fast builds, simplicity, and lightweight concurrency via goroutines and channels." },
    { id: "cs:c", name: "c", aliases: ["c language"], category: "programming", definition: "C is a foundational procedural systems programming language providing direct memory access, deterministic performance, and minimal runtime overhead." },
    { id: "cs:html", name: "html", category: "programming", definition: "HTML (HyperText Markup Language) is the standard markup language structuring documents and interfaces on the World Wide Web." },
    { id: "cs:css", name: "css", category: "programming", definition: "CSS (Cascading Style Sheets) defines the visual layout, typography, colors, and responsive styling of HTML documents." },
    { id: "ai:nn", name: "neural network", aliases: ["neural networks", "deep learning"], category: "ai", definition: "A neural network is a parameterized composition of linear transformations and nonlinear activations trained via gradient descent and backpropagation to approximate functions from data." },
    { id: "ai:transformer", name: "transformer", aliases: ["transformers", "attention"], category: "ai", definition: "A Transformer is a sequence architecture built on multi-head self-attention (Softmax(QKᵀ/√d)V) and feedforward layers, costing O(N²d) per layer." },
    { id: "ai:gnn", name: "gnn", aliases: ["graph neural network"], category: "ai", definition: "A Graph Neural Network (GNN) updates node representations by passing and aggregating messages along sparse typed edges in O(|E|·d·r) time." },
    { id: "ai:rl", name: "reinforcement learning", aliases: ["rl"], category: "ai", definition: "Reinforcement learning trains an agent to choose actions maximizing cumulative reward through environment interaction, feedback, and credit assignment." },
    // Everyday World & Geography
    { id: "geo:continents", name: "continents", aliases: ["how many continents"], category: "geography", definition: "Earth has 7 continents: Africa, Antarctica, Asia, Australia/Oceania, Europe, North America, and South America." },
    { id: "geo:oceans", name: "oceans", aliases: ["how many oceans"], category: "geography", definition: "Earth has 5 named ocean basins: the Pacific, Atlantic, Indian, Southern (Antarctic), and Arctic Oceans." },
    { id: "econ:inflation", name: "inflation", category: "economics", definition: "Inflation is a sustained increase in the general price level of goods and services over time, reducing the purchasing power of each unit of currency." },
    { id: "econ:gdp", name: "gdp", category: "economics", definition: "GDP (Gross Domestic Product) is the total monetary value of all final goods and services produced within a country's borders in a given period." },
];
const WORLD_CAPITALS = {
    france: "Paris",
    japan: "Tokyo",
    "united states": "Washington, D.C.",
    usa: "Washington, D.C.",
    us: "Washington, D.C.",
    america: "Washington, D.C.",
    "united kingdom": "London",
    uk: "London",
    england: "London",
    britain: "London",
    germany: "Berlin",
    italy: "Rome",
    spain: "Madrid",
    portugal: "Lisbon",
    netherlands: "Amsterdam",
    belgium: "Brussels",
    switzerland: "Bern",
    austria: "Vienna",
    poland: "Warsaw",
    sweden: "Stockholm",
    norway: "Oslo",
    denmark: "Copenhagen",
    finland: "Helsinki",
    ireland: "Dublin",
    greece: "Athens",
    turkey: "Ankara",
    russia: "Moscow",
    ukraine: "Kyiv",
    china: "Beijing",
    india: "New Delhi",
    "south korea": "Seoul",
    korea: "Seoul",
    vietnam: "Hanoi",
    thailand: "Bangkok",
    indonesia: "Jakarta",
    philippines: "Manila",
    singapore: "Singapore",
    australia: "Canberra",
    "new zealand": "Wellington",
    canada: "Ottawa",
    mexico: "Mexico City",
    brazil: "Brasília",
    argentina: "Buenos Aires",
    chile: "Santiago",
    colombia: "Bogotá",
    peru: "Lima",
    egypt: "Cairo",
    "south africa": "Pretoria (administrative), Cape Town (legislative), Bloemfontein (judicial)",
    nigeria: "Abuja",
    kenya: "Nairobi",
    israel: "Jerusalem",
    "saudi arabia": "Riyadh",
    uae: "Abu Dhabi",
};
const COLOR_MIXES = {
    "blue+red": "purple (magenta in additive light)",
    "red+yellow": "orange",
    "blue+yellow": "green",
    "black+white": "gray",
    "red+white": "pink",
    "blue+green": "cyan / teal",
    "green+red": "yellow (in additive RGB light) or brown (in subtractive pigment)",
    "blue+white": "light blue / sky blue",
};
function detectFramework(lower) {
    if (/\bnext\.?js\b|\bnextjs\b/.test(lower))
        return "nextjs";
    if (/\breact\b/.test(lower))
        return "react";
    if (/\bexpress(?:\.js)?\b/.test(lower))
        return "express";
    if (/\bfastapi\b/.test(lower))
        return "fastapi";
    if (/\bflask\b/.test(lower))
        return "flask";
    return null;
}
function detectLanguage(lower, framework) {
    if (/\btypescript\b|\bts\b/.test(lower))
        return { lang: "typescript", explicit: true };
    if (/\bjavascript\b|\bjs\b|\bnode\b/.test(lower))
        return { lang: "javascript", explicit: true };
    if (/\brust\b/.test(lower))
        return { lang: "rust", explicit: true };
    if (/\bgolang\b|\bin\s+go\b|\bgo\s+(program|code|function|script)\b/.test(lower))
        return { lang: "go", explicit: true };
    if (/\bc\+\+(?![a-z0-9_])|\bcpp\b/.test(lower))
        return { lang: "cpp", explicit: true };
    if (/\bin\s+c(?![a-z0-9_+])|\bc\s+(program|code|function)\b/.test(lower))
        return { lang: "c", explicit: true };
    if (/\bjava\b/.test(lower))
        return { lang: "java", explicit: true };
    if (/\bbash\b|\bshell\b|\bsh\b/.test(lower))
        return { lang: "bash", explicit: true };
    if (/\bhtml\b|\bwebpage\b|\bweb\s+page\b/.test(lower))
        return { lang: "html", explicit: true };
    if (/\bsql\b/.test(lower))
        return { lang: "sql", explicit: true };
    if (/\bpython\b|\bpy\b/.test(lower))
        return { lang: "python", explicit: true };
    if (framework === "nextjs" || framework === "react" || framework === "express")
        return { lang: "typescript", explicit: false };
    return { lang: "python", explicit: false };
}
function wrapCode(lang, code, note) {
    return `${note ? note + "\n\n" : ""}\`\`\`${lang}\n${code.trim()}\n\`\`\``;
}
export function tryGenerateCode(rawInput) {
    const text = rawInput.trim();
    const lower = text.toLowerCase();
    const framework = detectFramework(lower);
    const { lang } = detectLanguage(lower, framework);
    const isCodeIntent = /\b(write|create|make|generate|code|implement|print|build|show\s+me|give\s+me|python|javascript|typescript|rust|go|c\+\+|bash|sql|nextjs|next\.js|react|express|fastapi|flask)\b/.test(lower) &&
        /\b(program|code|script|function|class|app|server|api|route|component|endpoint|page|query|hello\s*world|fibonacci|fizzbuzz|factorial|prime|palindrome|reverse|binary\s*search|quicksort|merge\s*sort|sort|http|json|csv|lru\s*cache|cache|dijkstra|shortest\s+path|trie|heap)\b/.test(lower);
    const directSnippet = /^(hello\s*world|fizzbuzz|fibonacci|quicksort|binary\s*search)\s*(program|code|in\s+\w+)?$/i.test(lower);
    if (!isCodeIntent && !directSnippet)
        return null;
    const steps = [{ op: "eval", detail: `synthesize_code(lang=${lang}, framework=${framework ?? "none"})` }];
    const customMsg = /["']([^"']+)["']/.exec(text)?.[1] ?? "Hello, World!";
    // Framework-constrained synthesis FIRST (never drop framework constraint to fall back to Python!)
    if (framework === "nextjs") {
        const code = `// app/api/hello/route.ts (Next.js App Router API endpoint)\nimport { NextResponse } from "next/server";\n\nexport async function GET() {\n  return NextResponse.json({ message: "${customMsg}" });\n}\n\n// app/page.tsx (Server Component)\nexport default function HomePage() {\n  return (\n    <main style={{ padding: "2rem", fontFamily: "sans-serif" }}>\n      <h1>${customMsg}</h1>\n      <p>Next.js App Router server running on http://localhost:3000</p>\n    </main>\n  );\n}`;
        return {
            handled: true,
            answer: wrapCode("typescript", code, `Here is a **Next.js App Router** Hello World server (\`npx create-next-app@latest\` then \`npm run dev\`):`),
            steps,
            confidence: 0.98,
        };
    }
    if (framework === "express") {
        const code = lang === "typescript"
            ? `import express, { Request, Response } from "express";\n\nconst app = express();\napp.use(express.json());\n\napp.get("/", (_req: Request, res: Response) => {\n  res.json({ message: "${customMsg}" });\n});\n\napp.listen(3000, () => console.log("Express server listening on http://localhost:3000"));`
            : `import express from "express";\n\nconst app = express();\napp.use(express.json());\n\napp.get("/", (_req, res) => res.json({ message: "${customMsg}" }));\n\napp.listen(3000, () => console.log("Express server listening on http://localhost:3000"));`;
        return { handled: true, answer: wrapCode(lang, code, `Here is an **Express** server in **${lang}**:`), steps, confidence: 0.98 };
    }
    if (framework === "fastapi") {
        const code = `from fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get("/")\ndef read_root():\n    return {"message": "${customMsg}"}\n\n# Run: uvicorn main:app --reload --port 8000`;
        return { handled: true, answer: wrapCode("python", code, `Here is a **FastAPI** server:`), steps, confidence: 0.98 };
    }
    if (framework === "flask") {
        const code = `from flask import Flask, jsonify\n\napp = Flask(__name__)\n\n@app.get("/")\ndef hello():\n    return jsonify(message="${customMsg}")\n\nif __name__ == "__main__":\n    app.run(host="127.0.0.1", port=5000, debug=True)`;
        return { handled: true, answer: wrapCode("python", code, `Here is a **Flask** server:`), steps, confidence: 0.98 };
    }
    if (framework === "react") {
        const code = `import { useState } from "react";\n\nexport default function Counter() {\n  const [count, setCount] = useState(0);\n  return (\n    <div style={{ padding: 24 }}>\n      <h1>${customMsg}</h1>\n      <button onClick={() => setCount((c) => c + 1)}>Count: {count}</button>\n    </div>\n  );\n}`;
        return { handled: true, answer: wrapCode("tsx", code, `Here is a **React** component:`), steps, confidence: 0.97 };
    }
    // 0. Read / parse JSON or CSV file
    if (/\b(read|load|parse)\b.*\bjson\b/.test(lower)) {
        const code = lang === "javascript" || lang === "typescript"
            ? `import fs from "node:fs";\n\nconst data = JSON.parse(fs.readFileSync("data.json", "utf8"));\nconsole.log(data);`
            : `import json\nfrom pathlib import Path\n\nwith Path("data.json").open("r", encoding="utf-8") as f:\n    data = json.load(f)\n\nprint(data)`;
        const usedLang = lang === "javascript" || lang === "typescript" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code, `Read and parse a **JSON** file in **${usedLang}**:`), steps, confidence: 0.96 };
    }
    if (/\b(read|load|parse)\b.*\bcsv\b/.test(lower)) {
        const code = lang === "javascript" || lang === "typescript"
            ? `import fs from "node:fs";\n\nconst lines = fs.readFileSync("data.csv", "utf8").trim().split(/\\r?\\n/);\nconst [header, ...rows] = lines.map((l) => l.split(","));\nconsole.log({ header, rowCount: rows.length });`
            : `import csv\nfrom pathlib import Path\n\nwith Path("data.csv").open("r", encoding="utf-8", newline="") as f:\n    rows = list(csv.DictReader(f))\n\nprint(f"Loaded {len(rows)} rows")`;
        const usedLang = lang === "javascript" || lang === "typescript" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code, `Read and parse a **CSV** file in **${usedLang}**:`), steps, confidence: 0.96 };
    }
    // 0.5 HTTP / Web Server BEFORE plain Hello World so "hello world server" emits a server, not print()!
    if (/\b(http|web\s*server|server)\b/.test(lower)) {
        const code = lang === "javascript" || lang === "typescript"
            ? `import http from "node:http";\n\nconst server = http.createServer((req, res) => {\n  res.writeHead(200, { "content-type": "application/json" });\n  res.end(JSON.stringify({ ok: true, message: "${customMsg}", path: req.url }));\n});\n\nserver.listen(8080, () => console.log("Listening on http://localhost:8080"));`
            : lang === "go"
                ? `package main\n\nimport (\n\t"fmt"\n\t"net/http"\n)\n\nfunc main() {\n\thttp.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {\n\t\tfmt.Fprintln(w, "${customMsg}")\n\t})\n\thttp.ListenAndServe(":8080", nil)\n}`
                : `from http.server import BaseHTTPRequestHandler, HTTPServer\nimport json\n\nclass Handler(BaseHTTPRequestHandler):\n    def do_GET(self):\n        self.send_response(200)\n        self.send_header("Content-Type", "application/json")\n        self.end_headers()\n        self.wfile.write(json.dumps({"ok": True, "message": "${customMsg}", "path": self.path}).encode())\n\nHTTPServer(("127.0.0.1", 8080), Handler).serve_forever()`;
        const usedLang = lang === "javascript" || lang === "typescript" || lang === "go" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code, `Minimal **HTTP server** in **${usedLang}**:`), steps, confidence: 0.97 };
    }
    // 1. Hello World
    if (/hello\s*world/.test(lower)) {
        const snippets = {
            python: `def main() -> None:\n    print("${customMsg}")\n\nif __name__ == "__main__":\n    main()`,
            javascript: `console.log("${customMsg}");`,
            typescript: `const message: string = "${customMsg}";\nconsole.log(message);`,
            rust: `fn main() {\n    println!("${customMsg}");\n}`,
            go: `package main\n\nimport "fmt"\n\nfunc main() {\n\tfmt.Println("${customMsg}")\n}`,
            c: `#include <stdio.h>\n\nint main(void) {\n    printf("${customMsg}\\n");\n    return 0;\n}`,
            cpp: `#include <iostream>\n\nint main() {\n    std::cout << "${customMsg}" << std::endl;\n    return 0;\n}`,
            java: `public class Main {\n    public static void main(String[] args) {\n        System.out.println("${customMsg}");\n    }\n}`,
            bash: `#!/usr/bin/env bash\necho "${customMsg}"`,
            html: `<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8"><title>Hello World</title></head>\n<body>\n  <h1>${customMsg}</h1>\n</body>\n</html>`,
            sql: `SELECT '${customMsg}' AS greeting;`,
        };
        steps.push({ op: "eval", detail: `template=hello_world, msg="${customMsg}"` });
        return {
            handled: true,
            answer: wrapCode(lang, snippets[lang], `Here is a **Hello World** program in **${lang}**:`),
            steps,
            confidence: 0.98,
        };
    }
    // 2. FizzBuzz
    if (/fizz\s*buzz/.test(lower)) {
        const snippets = {
            python: `for n in range(1, 101):\n    out = ("Fizz" if n % 3 == 0 else "") + ("Buzz" if n % 5 == 0 else "")\n    print(out or n)`,
            javascript: `for (let n = 1; n <= 100; n++) {\n  const out = (n % 3 === 0 ? "Fizz" : "") + (n % 5 === 0 ? "Buzz" : "");\n  console.log(out || n);\n}`,
            typescript: `for (let n = 1; n <= 100; n++) {\n  const out: string = (n % 3 === 0 ? "Fizz" : "") + (n % 5 === 0 ? "Buzz" : "");\n  console.log(out || n);\n}`,
            rust: `fn main() {\n    for n in 1..=100 {\n        match (n % 3, n % 5) {\n            (0, 0) => println!("FizzBuzz"),\n            (0, _) => println!("Fizz"),\n            (_, 0) => println!("Buzz"),\n            _ => println!("{n}"),\n        }\n    }\n}`,
            go: `package main\n\nimport "fmt"\n\nfunc main() {\n\tfor n := 1; n <= 100; n++ {\n\t\tswitch {\n\t\tcase n%15 == 0: fmt.Println("FizzBuzz")\n\t\tcase n%3 == 0:  fmt.Println("Fizz")\n\t\tcase n%5 == 0:  fmt.Println("Buzz")\n\t\tdefault:        fmt.Println(n)\n\t\t}\n\t}\n}`,
        };
        const code = snippets[lang] ?? snippets.python;
        return { handled: true, answer: wrapCode(snippets[lang] ? lang : "python", code, `**FizzBuzz** in **${snippets[lang] ? lang : "python"}**:`), steps, confidence: 0.97 };
    }
    // 3. Fibonacci
    if (/fibonacci/.test(lower)) {
        const snippets = {
            python: `def fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    seq = []\n    for _ in range(n):\n        seq.append(a)\n        a, b = b, a + b\n    return seq\n\nprint(fibonacci(10))`,
            javascript: `function fibonacci(n) {\n  let a = 0, b = 1;\n  const seq = [];\n  for (let i = 0; i < n; i++) {\n    seq.push(a);\n    [a, b] = [b, a + b];\n  }\n  return seq;\n}\nconsole.log(fibonacci(10));`,
            typescript: `export function fibonacci(n: number): number[] {\n  let a = 0, b = 1;\n  const seq: number[] = [];\n  for (let i = 0; i < n; i++) {\n    seq.push(a);\n    [a, b] = [b, a + b];\n  }\n  return seq;\n}`,
            rust: `fn fibonacci(n: usize) -> Vec<u64> {\n    let (mut a, mut b) = (0u64, 1u64);\n    let mut out = Vec::with_capacity(n);\n    for _ in 0..n {\n        out.push(a);\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    out\n}\n\nfn main() {\n    println!("{:?}", fibonacci(10));\n}`,
            go: `package main\n\nimport "fmt"\n\nfunc fibonacci(n int) []int {\n\ta, b := 0, 1\n\tout := make([]int, 0, n)\n\tfor i := 0; i < n; i++ {\n\t\tout = append(out, a)\n\t\ta, b = b, a+b\n\t}\n\treturn out\n}\n\nfunc main() { fmt.Println(fibonacci(10)) }`,
        };
        const usedLang = snippets[lang] ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, snippets[usedLang], `Iterative $O(n)$ **Fibonacci** in **${usedLang}**:`), steps, confidence: 0.97 };
    }
    // 4. Factorial
    if (/factorial/.test(lower)) {
        const snippets = {
            python: `def factorial(n: int) -> int:\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n\nprint(factorial(10))`,
            javascript: `function factorial(n) {\n  let res = 1;\n  for (let i = 2; i <= n; i++) res *= i;\n  return res;\n}\nconsole.log(factorial(10));`,
            typescript: `export function factorial(n: number): number {\n  let res = 1;\n  for (let i = 2; i <= n; i++) res *= i;\n  return res;\n}`,
            rust: `fn factorial(n: u64) -> u64 {\n    (1..=n).product()\n}`,
        };
        const usedLang = snippets[lang] ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, snippets[usedLang], `**Factorial** in **${usedLang}**:`), steps, confidence: 0.97 };
    }
    // 5. Prime checker
    if (/prime/.test(lower)) {
        const snippets = {
            python: `def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n % 2 == 0:\n        return n == 2\n    d = 3\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 2\n    return True`,
            javascript: `function isPrime(n) {\n  if (n < 2) return false;\n  if (n % 2 === 0) return n === 2;\n  for (let d = 3; d * d <= n; d += 2) {\n    if (n % d === 0) return false;\n  }\n  return true;\n}`,
            typescript: `export function isPrime(n: number): boolean {\n  if (n < 2) return false;\n  if (n % 2 === 0) return n === 2;\n  for (let d = 3; d * d <= n; d += 2) {\n    if (n % d === 0) return false;\n  }\n  return true;\n}`,
        };
        const usedLang = snippets[lang] ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, snippets[usedLang], `$O(\\sqrt{n})$ **primality check** in **${usedLang}**:`), steps, confidence: 0.96 };
    }
    // 6. Binary search
    if (/binary\s*search/.test(lower)) {
        const code = lang === "javascript" || lang === "typescript"
            ? `function binarySearch(arr${lang === "typescript" ? ": number[]" : ""}, target${lang === "typescript" ? ": number" : ""})${lang === "typescript" ? ": number" : ""} {\n  let lo = 0, hi = arr.length - 1;\n  while (lo <= hi) {\n    const mid = (lo + hi) >>> 1;\n    if (arr[mid] === target) return mid;\n    if (arr[mid] < target) lo = mid + 1;\n    else hi = mid - 1;\n  }\n  return -1;\n}`
            : `def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1`;
        const usedLang = lang === "javascript" || lang === "typescript" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code, `$O(\\log n)$ **binary search** in **${usedLang}**:`), steps, confidence: 0.97 };
    }
    // 7. Quicksort / sorting
    if (/quicksort|sort/.test(lower)) {
        const code = lang === "javascript" || lang === "typescript"
            ? `function quickSort(arr${lang === "typescript" ? ": number[]" : ""})${lang === "typescript" ? ": number[]" : ""} {\n  if (arr.length <= 1) return arr;\n  const pivot = arr[Math.floor(arr.length / 2)];\n  return [\n    ...quickSort(arr.filter((x) => x < pivot)),\n    ...arr.filter((x) => x === pivot),\n    ...quickSort(arr.filter((x) => x > pivot)),\n  ];\n}`
            : `def quicksort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return (\n        quicksort([x for x in arr if x < pivot])\n        + [x for x in arr if x == pivot]\n        + quicksort([x for x in arr if x > pivot])\n    )`;
        const usedLang = lang === "javascript" || lang === "typescript" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code, `**Quicksort** in **${usedLang}**:`), steps, confidence: 0.96 };
    }
    // 8. Reverse string / Palindrome
    if (/reverse|palindrome/.test(lower)) {
        const isPal = /palindrome/.test(lower);
        const code = isPal
            ? lang === "javascript" || lang === "typescript"
                ? `function isPalindrome(s${lang === "typescript" ? ": string" : ""}) {\n  const clean = s.toLowerCase().replace(/[^a-z0-9]/g, "");\n  return clean === [...clean].reverse().join("");\n}`
                : `def is_palindrome(s: str) -> bool:\n    clean = "".join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]`
            : lang === "javascript" || lang === "typescript"
                ? `const reverseString = (s${lang === "typescript" ? ": string" : ""}) => [...s].reverse().join("");`
                : `def reverse_string(s: str) -> str:\n    return s[::-1]`;
        const usedLang = lang === "javascript" || lang === "typescript" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code), steps, confidence: 0.96 };
    }
    // 9. Core Data Structures & Graph Algorithms (LRU Cache, Trie, BFS/DFS, Dijkstra)
    if (/lru\s*cache/i.test(lower)) {
        const code = lang === "javascript" || lang === "typescript"
            ? `export class LRUCache${lang === "typescript" ? "<K, V>" : ""} {\n  private map = new Map${lang === "typescript" ? "<K, V>" : ""}();\n  constructor(private readonly capacity${lang === "typescript" ? ": number" : ""}) {}\n  get(key${lang === "typescript" ? ": K" : ""})${lang === "typescript" ? ": V | undefined" : ""} {\n    if (!this.map.has(key)) return undefined;\n    const val = this.map.get(key)!;\n    this.map.delete(key);\n    this.map.set(key, val);\n    return val;\n  }\n  put(key${lang === "typescript" ? ": K" : ""}, value${lang === "typescript" ? ": V" : ""})${lang === "typescript" ? ": void" : ""} {\n    if (this.map.has(key)) this.map.delete(key);\n    this.map.set(key, value);\n    if (this.map.size > this.capacity) {\n      const oldest = this.map.keys().next().value!;\n      this.map.delete(oldest);\n    }\n  }\n}`
            : `from collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache: OrderedDict = OrderedDict()\n\n    def get(self, key):\n        if key not in self.cache:\n            return -1\n        self.cache.move_to_end(key)\n        return self.cache[key]\n\n    def put(self, key, value) -> None:\n        if key in self.cache:\n            self.cache.move_to_end(key)\n        self.cache[key] = value\n        if len(self.cache) > self.capacity:\n            self.cache.popitem(last=False)`;
        const usedLang = lang === "javascript" || lang === "typescript" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code, `$O(1)$ **LRU Cache** in **${usedLang}**:`), steps, confidence: 0.97 };
    }
    if (/\b(dijkstra|shortest\s+path)\b/i.test(lower)) {
        const code = `import heapq\n\ndef dijkstra(graph: dict[str, list[tuple[str, float]]], start: str) -> dict[str, float]:\n    dist = {start: 0.0}\n    pq = [(0.0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float("inf")):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float("inf")):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist`;
        return { handled: true, answer: wrapCode("python", code, `$O((V + E) \\log V)$ **Dijkstra's shortest path** in **python**:`), steps, confidence: 0.97 };
    }
    // 10. HTTP Server
    if (/http|web\s*server|server/.test(lower)) {
        const code = lang === "javascript" || lang === "typescript"
            ? `import http from "node:http";\n\nconst server = http.createServer((req, res) => {\n  res.writeHead(200, { "content-type": "application/json" });\n  res.end(JSON.stringify({ ok: true, path: req.url }));\n});\n\nserver.listen(8080, () => console.log("Listening on http://localhost:8080"));`
            : `from http.server import BaseHTTPRequestHandler, HTTPServer\nimport json\n\nclass Handler(BaseHTTPRequestHandler):\n    def do_GET(self):\n        self.send_response(200)\n        self.send_header("Content-Type", "application/json")\n        self.end_headers()\n        self.wfile.write(json.dumps({"ok": True, "path": self.path}).encode())\n\nHTTPServer(("127.0.0.1", 8080), Handler).serve_forever()`;
        const usedLang = lang === "javascript" || lang === "typescript" ? lang : "python";
        return { handled: true, answer: wrapCode(usedLang, code, `Minimal **HTTP server** in **${usedLang}**:`), steps, confidence: 0.96 };
    }
    return null;
}
// ─── 3. Number Theory, Text Transforms, Date/Time, Geography & Syllogisms ────
export function tryBasicKnowledgeAndTools(rawInput, lookupConcept) {
    const text = rawInput.trim();
    const lower = text.toLowerCase().replace(/[?!.]+$/, "").trim();
    const steps = [];
    // 1. Capital of <country>
    const capMatch = /^(?:what\s+is\s+|what's\s+)?(?:the\s+)?capital\s+(?:city\s+)?of\s+(.+)$/i.exec(lower);
    if (capMatch) {
        const country = capMatch[1].trim();
        const cap = WORLD_CAPITALS[country];
        if (cap) {
            steps.push({ op: "lookup", detail: `world_capitals["${country}"] -> "${cap}"` });
            return { handled: true, value: cap, answer: `The capital of **${titleCase(country)}** is **${cap}**.`, steps, confidence: 0.99 };
        }
    }
    // 2. Color mixing: "what do red and blue make?" / "mix red and yellow"
    const mixMatch = /(?:what\s+(?:do|does)\s+|mix\s+)([a-z]+)\s+(?:and|\+|with)\s+([a-z]+)(?:\s+make|\s+create|\s+produce)?$/i.exec(lower);
    if (mixMatch) {
        const pair = [mixMatch[1].toLowerCase(), mixMatch[2].toLowerCase()].sort().join("+");
        const res = COLOR_MIXES[pair];
        if (res) {
            steps.push({ op: "lookup", detail: `color_mix(${pair}) -> "${res}"` });
            return { handled: true, value: res, answer: `Mixing **${mixMatch[1]}** and **${mixMatch[2]}** produces **${res}**.`, steps, confidence: 0.97 };
        }
    }
    // 3. Compare / Difference between X and Y
    const cmpMatch = /^(?:compare|what\s+is\s+the\s+difference\s+between|difference\s+between)\s+([a-z0-9_\s-]+?)\s+(?:and|vs\.?|versus)\s+([a-z0-9_\s-]+)$/i.exec(lower);
    if (cmpMatch) {
        const a = lookupConcept(cmpMatch[1].trim());
        const b = lookupConcept(cmpMatch[2].trim());
        if (a && b) {
            steps.push({ op: "lookup", detail: `compare("${a.id}", "${b.id}")` });
            return {
                handled: true,
                answer: `**${a.name}** (${a.category}): ${a.definition}\n\n**${b.name}** (${b.category}): ${b.definition}`,
                steps,
                confidence: 0.95,
            };
        }
    }
    // 4. Date & Time
    if (/^(?:what\s+time\s+is\s+it|current\s+time|time\s+now)$/.test(lower)) {
        const now = new Date();
        steps.push({ op: "eval", detail: `clock.now() -> ${now.toISOString()}` });
        return { handled: true, answer: `The current local time is **${now.toLocaleTimeString()}** (${now.toDateString()}).`, steps, confidence: 0.99 };
    }
    if (/^(?:what(?:'s|\s+is)\s+(?:today'?s\s+)?date|what\s+day\s+is\s+(?:it|today)|today'?s\s+date)$/.test(lower)) {
        const now = new Date();
        steps.push({ op: "eval", detail: `clock.date() -> ${now.toDateString()}` });
        return { handled: true, answer: `Today is **${now.toLocaleDateString(undefined, { weekday: "long", year: "numeric", month: "long", day: "numeric" })}**.`, steps, confidence: 0.99 };
    }
    // 5. Primality, prime factors, factorial, fibonacci, base conversions
    const primeQ = /^is\s+(\d+)\s+(?:a\s+)?prime(?:\s+number)?$/i.exec(lower);
    if (primeQ) {
        const n = Number(primeQ[1]);
        if (Number.isSafeInteger(n) && n <= 1e12) {
            const p = checkPrime(n);
            const factors = p || n < 2 ? [] : factorize(n);
            steps.push({ op: "eval", detail: `is_prime(${n}) -> ${p}` });
            return {
                handled: true,
                value: p,
                answer: p ? `Yes — **${n}** is a prime number.` : `No — **${n}** is not prime${factors.length ? ` (prime factorization: \`${factors.join(" × ")}\`)` : ""}.`,
                steps,
                confidence: 0.99,
            };
        }
    }
    const factQ = /^(?:prime\s+)?factors?\s+of\s+(\d+)$/i.exec(lower);
    if (factQ) {
        const n = Number(factQ[1]);
        if (Number.isSafeInteger(n) && n >= 2 && n <= 1e12) {
            const pf = factorize(n);
            steps.push({ op: "eval", detail: `factorize(${n}) -> [${pf.join(", ")}]` });
            return { handled: true, value: pf.join(" * "), answer: `Prime factorization of **${n}**: \`${pf.join(" × ")}\``, steps, confidence: 0.99 };
        }
    }
    const factorialQ = /^(?:what\s+is\s+)?(?:factorial\s+(?:of\s+)?(\d+)|(\d+)!)$/i.exec(lower);
    if (factorialQ) {
        const n = Number(factorialQ[1] ?? factorialQ[2]);
        if (Number.isInteger(n) && n >= 0 && n <= 170) {
            let big = 1n;
            for (let i = 2n; i <= BigInt(n); i++)
                big *= i;
            const out = big.toString();
            steps.push({ op: "eval", detail: `${n}! = ${out.length > 40 ? out.slice(0, 36) + "…" : out}` });
            return { handled: true, value: out, answer: `**${n}! = ${out}**`, steps, confidence: 0.99 };
        }
    }
    const fibQ = /^(?:first\s+(\d+)\s+fibonacci|fibonacci\s+(?:of\s+)?(\d+))$/i.exec(lower);
    if (fibQ) {
        const n = Number(fibQ[1] ?? fibQ[2]);
        if (Number.isInteger(n) && n >= 1 && n <= 50) {
            const seq = [];
            let a = 0n, b = 1n;
            for (let i = 0; i < n; i++) {
                seq.push(a);
                [a, b] = [b, a + b];
            }
            const list = seq.map((x) => x.toString()).join(", ");
            steps.push({ op: "eval", detail: `fibonacci(${n})` });
            return { handled: true, answer: `First **${n}** Fibonacci numbers:\n\`${list}\``, steps, confidence: 0.99 };
        }
    }
    const baseQ = /^(?:convert\s+|what\s+is\s+)?(\d+)\s+(?:in|to)\s+(binary|hex|hexadecimal|octal)$/i.exec(lower) ||
        /^(binary|hex|hexadecimal|octal)\s+(?:of\s+)?(\d+)$/i.exec(lower);
    if (baseQ) {
        const isNumFirst = /^\d+$/.test(baseQ[1]);
        const n = Number(isNumFirst ? baseQ[1] : baseQ[2]);
        const baseName = (isNumFirst ? baseQ[2] : baseQ[1]).toLowerCase();
        const radix = baseName.startsWith("bin") ? 2 : baseName.startsWith("oct") ? 8 : 16;
        const prefix = radix === 2 ? "0b" : radix === 8 ? "0o" : "0x";
        const out = prefix + n.toString(radix).toUpperCase();
        steps.push({ op: "convert", detail: `base10(${n}) -> base${radix}(${out})` });
        return { handled: true, value: out, answer: `**${n}** in ${baseName} is \`${out}\`.`, steps, confidence: 0.99 };
    }
    // 6. String utilities: reverse, palindrome, word count, uppercase/lowercase
    const revQ = /^reverse\s+(?:the\s+string\s+)?["']?(.+?)["']?$/i.exec(text.trim());
    if (revQ && !/program|code|function/i.test(lower)) {
        const s = revQ[1];
        const rev = [...s].reverse().join("");
        steps.push({ op: "eval", detail: `reverse("${s}") -> "${rev}"` });
        return { handled: true, value: rev, answer: `\`${rev}\``, steps, confidence: 0.99 };
    }
    const palQ = /^is\s+["']?([a-z0-9\s]+?)["']?\s+a\s+palindrome$/i.exec(lower);
    if (palQ) {
        const raw = palQ[1].trim();
        const clean = raw.replace(/[^a-z0-9]/g, "");
        const ok = clean.length > 0 && clean === [...clean].reverse().join("");
        steps.push({ op: "eval", detail: `is_palindrome("${raw}") -> ${ok}` });
        return { handled: true, value: ok, answer: ok ? `Yes — **"${raw}"** is a palindrome.` : `No — **"${raw}"** is not a palindrome.`, steps, confidence: 0.99 };
    }
    // 7. Forward-chaining syllogism deduction: "All humans are mortal. Socrates is a human. Is Socrates mortal?"
    const syllogism = trySyllogism(text);
    if (syllogism)
        return syllogism;
    return null;
}
function trySyllogism(text) {
    const sentences = text.split(/[.;\n]+/).map((s) => s.trim()).filter(Boolean);
    if (sentences.length < 2)
        return null;
    const rules = [];
    const facts = [];
    let query = null;
    const normNoun = (s) => s.toLowerCase().replace(/^(?:a|an|the)\s+/, "").replace(/s$/, "").trim();
    for (const s of sentences) {
        const allM = /^all\s+([a-z\s]+?)\s+are\s+([a-z\s]+)$/i.exec(s);
        if (allM) {
            rules.push({ from: normNoun(allM[1]), to: normNoun(allM[2]) });
            continue;
        }
        const qM = /^is\s+([a-z0-9_\s]+?)\s+(?:a\s+|an\s+)?([a-z\s]+)\??$/i.exec(s);
        if (qM) {
            query = { entity: qM[1].trim(), prop: normNoun(qM[2]) };
            continue;
        }
        const factM = /^([a-z0-9_\s]+?)\s+is\s+(?:a\s+|an\s+)?([a-z\s]+)$/i.exec(s);
        if (factM) {
            facts.push({ entity: factM[1].trim(), prop: normNoun(factM[2]) });
        }
    }
    if (!query || rules.length === 0 || facts.length === 0)
        return null;
    // Forward-chain properties for query.entity
    const derived = new Set();
    const chain = [];
    for (const f of facts) {
        if (f.entity.toLowerCase() === query.entity.toLowerCase()) {
            derived.add(f.prop);
            chain.push({ op: "logic", detail: `fact: ${f.entity} ∈ ${f.prop}` });
        }
    }
    let changed = true;
    let guard = 0;
    while (changed && guard++ < 16) {
        changed = false;
        for (const r of rules) {
            if (derived.has(r.from) && !derived.has(r.to)) {
                derived.add(r.to);
                chain.push({ op: "logic", detail: `modus_ponens: (${r.from} ⊆ ${r.to}) => ${query.entity} ∈ ${r.to}` });
                changed = true;
            }
        }
    }
    const holds = derived.has(query.prop);
    return {
        handled: true,
        value: holds,
        answer: holds
            ? `**Yes** — by forward-chaining deduction, **${query.entity}** is **${query.prop}**.\n\n${chain.map((c) => `• \`${c.detail}\``).join("\n")}`
            : `Cannot deduce that **${query.entity}** is **${query.prop}** from the stated premises.`,
        steps: chain,
        confidence: 0.99,
    };
}
function checkPrime(n) {
    if (n < 2)
        return false;
    if (n % 2 === 0)
        return n === 2;
    for (let d = 3; d * d <= n; d += 2) {
        if (n % d === 0)
            return false;
    }
    return true;
}
function factorize(n) {
    const out = [];
    let rem = n;
    while (rem % 2 === 0) {
        out.push(2);
        rem /= 2;
    }
    for (let d = 3; d * d <= rem; d += 2) {
        while (rem % d === 0) {
            out.push(d);
            rem /= d;
        }
    }
    if (rem > 1)
        out.push(rem);
    return out;
}
function titleCase(s) {
    return s.replace(/\b\w/g, (c) => c.toUpperCase());
}
//# sourceMappingURL=knowledge.js.map