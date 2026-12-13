#!/usr/bin/env python3
"""
Mine a clean, high-precision Technical, Scientific & General Acronym / Abbreviation Table
(`dick_acronyms_v1.json`) from our GB10 corpora (Simple Wikipedia + OpenAlex + WordNet)
combined with core ML/AI/CS/Engineering acronyms.

Pattern: extracts parenthetical definitions like `"Neural Network (NN)"`, `"Convolutional Neural Network (CNN)"`,
`"Application Programming Interface (API)"`, validates expansion-initial alignment, deduplicates by corpus support,
and exports `acronym -> { expansion, category, definition, support, source }`.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

# Pattern: "Capitalized Multi Word Phrase (ACRONYM)" or "phrase (ACR)"
PAREN_ACR_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9-]+(?:\s+[A-Za-z][A-Za-z0-9-]+){1,5})\s*\(([A-Z][A-Z0-9]{1,6})\)")

# High-value core ML, AI, CS, Web, Robotics & Systems acronyms (guaranteed clean expansions + defs)
CORE_ACRONYMS: list[tuple[str, str, str, str]] = [
    ("nn", "neural network", "ai", "A parameterized composition of linear transformations and nonlinear activations trained via gradient descent and backpropagation."),
    ("ann", "artificial neural network", "ai", "A computational model inspired by biological neurons composed of layered weights and nonlinear activations."),
    ("dnn", "deep neural network", "ai", "An artificial neural network with multiple hidden layers capable of learning hierarchical representations."),
    ("mlp", "multilayer perceptron", "ai", "A feedforward neural network with fully connected dense layers and nonlinear activation functions."),
    ("cnn", "convolutional neural network", "ai", "A neural network using learnable spatial/temporal convolution kernels, widely used for vision and signal processing."),
    ("rnn", "recurrent neural network", "ai", "A neural network with recurrent hidden state for sequential data modeling."),
    ("lstm", "long short-term memory", "ai", "A gated recurrent neural network architecture designed to capture long-range temporal dependencies without vanishing gradients."),
    ("gru", "gated recurrent unit", "ai", "A streamlined gated recurrent neural network unit using reset and update gates."),
    ("gnn", "graph neural network", "ai", "A neural network that performs message passing and representation learning directly over graph-structured data."),
    ("gan", "generative adversarial network", "ai", "A generative model pairing a generator and discriminator trained in a minimax game."),
    ("vae", "variational autoencoder", "ai", "A probabilistic latent-variable generative model trained by maximizing the evidence lower bound (ELBO)."),
    ("llm", "large language model", "ai", "A large-scale neural network trained on text corpora to model and generate natural language and code."),
    ("vlm", "vision-language model", "ai", "A multimodal neural network that jointly processes visual inputs (images/video) and natural language."),
    ("ml", "machine learning", "ai", "The study and engineering of algorithms that improve performance on tasks from data and experience."),
    ("dl", "deep learning", "ai", "Machine learning based on multi-layer neural networks trained with gradient-based optimization."),
    ("ai", "artificial intelligence", "ai", "The field of building systems capable of perception, reasoning, planning, learning, and action."),
    ("agi", "artificial general intelligence", "ai", "Autonomous intelligence capable of generalizing across broad cognitive, physical, and engineering tasks."),
    ("rl", "reinforcement learning", "ai", "Learning policies that maximize cumulative reward through sequential interaction with an environment."),
    ("rlhf", "reinforcement learning from human feedback", "ai", "Training policies using reward signals derived from human preference judgments."),
    ("rlvr", "reinforcement learning with verifiable rewards", "ai", "Reinforcement learning driven by deterministic, programmatic state/execution verifiers rather than subjective preference models."),
    ("grpo", "group relative policy optimization", "ai", "A critic-free policy-gradient algorithm that normalizes rewards across a group of sampled rollouts per prompt."),
    ("ppo", "proximal policy optimization", "ai", "A clipped-surrogate policy-gradient algorithm stabilizing reinforcement learning updates."),
    ("sgd", "stochastic gradient descent", "ai", "First-order iterative optimization updating parameters along mini-batch gradient estimates."),
    ("relu", "rectified linear unit", "ai", "A piecewise-linear neural activation function defined as f(x) = max(0, x)."),
    ("gelu", "gaussian error linear unit", "ai", "A smooth neural activation function weighting inputs by their Gaussian cumulative probability."),
    ("nlp", "natural language processing", "ai", "Computational modeling, parsing, understanding, and generation of human language."),
    ("cv", "computer vision", "ai", "Computational perception and scene understanding from images, video, and depth sensors."),
    ("ocr", "optical character recognition", "ai", "Extracting machine-readable text from images or scanned documents."),
    ("tf", "tensorflow", "ai", "An open-source machine learning and numerical computation framework developed by Google, featuring Keras high-level APIs and XLA compilation."),
    ("gpu", "graphics processing unit", "computing", "A massively parallel processor specialized for matrix/tensor math, graphics rendering, and deep learning."),
    ("cpu", "central processing unit", "computing", "The primary general-purpose processor executing operating system and application instructions."),
    ("tpu", "tensor processing unit", "computing", "A custom ASIC accelerator designed specifically for high-throughput tensor matrix multiplications."),
    ("cuda", "compute unified device architecture", "computing", "NVIDIA's parallel computing platform and programming model for general-purpose GPU execution."),
    ("ram", "random-access memory", "computing", "Volatile high-speed working memory storing active program code and data."),
    ("os", "operating system", "computing", "System software managing hardware resources, processes, memory, filesystems, and I/O."),
    ("vm", "virtual machine", "computing", "A virtualized isolated computer environment running its own OS and processes."),
    ("api", "application programming interface", "software", "A formal contract of endpoints, functions, or protocols through which software components interact."),
    ("rest", "representational state transfer", "software", "An architectural style for stateless HTTP web APIs organized around resource URLs and standard verbs (GET, POST, PUT, DELETE)."),
    ("crud", "create, read, update, delete", "software", "The four fundamental persistence operations of a data store or resource API."),
    ("sql", "structured query language", "software", "A declarative language for defining, querying, and mutating relational databases."),
    ("orm", "object-relational mapping", "software", "A programming layer mapping relational database tables to typed objects in application code."),
    ("jwt", "json web token", "software", "A compact, URL-safe, cryptographically signed token format used for stateless authentication."),
    ("http", "hypertext transfer protocol", "networking", "The foundational request-response application protocol of the World Wide Web."),
    ("https", "hypertext transfer protocol secure", "networking", "HTTP encrypted over TLS for authenticated, confidential web communication."),
    ("tcp", "transmission control protocol", "networking", "A reliable, ordered, connection-oriented transport-layer internet protocol."),
    ("udp", "user datagram protocol", "networking", "A low-latency, connectionless transport-layer protocol without delivery guarantees."),
    ("dns", "domain name system", "networking", "The hierarchical distributed naming system mapping human-readable domains to IP addresses."),
    ("ssh", "secure shell", "networking", "A cryptographic network protocol for secure remote login, command execution, and tunneling."),
    ("html", "hypertext markup language", "software", "The standard declarative markup language defining structure and content of web pages."),
    ("css", "cascading style sheets", "software", "The style sheet language describing visual presentation and layout of HTML documents."),
    ("dom", "document object model", "software", "The live in-memory tree representation of an HTML/XML document manipulated by browser JavaScript."),
    ("json", "javascript object notation", "software", "A lightweight, human-readable text format for structured key-value and array data interchange."),
    ("cli", "command-line interface", "software", "A text-based interface for invoking programs, scripts, and developer tools."),
    ("sdk", "software development kit", "software", "A packaged collection of libraries, types, tools, and documentation for building against a platform."),
    ("ide", "integrated development environment", "software", "A software application combining code editing, debugging, build tools, and version control."),
    ("ast", "abstract syntax tree", "software", "A tree representation of the hierarchical syntactic structure of source code."),
    ("ci", "continuous integration", "software", "The practice of automatically building and testing code changes on every commit."),
    ("cd", "continuous delivery", "software", "Automated release pipelines capable of deploying verified builds reliably to production."),
    ("bfs", "breadth-first search", "algorithms", "A graph traversal algorithm exploring neighbors level-by-level using a FIFO queue."),
    ("dfs", "depth-first search", "algorithms", "A graph traversal algorithm exploring each branch deeply before backtracking."),
    ("dp", "dynamic programming", "algorithms", "An optimization method solving complex problems by caching overlapping subproblem solutions."),
    ("lru", "least recently used", "algorithms", "A cache eviction policy discarding the entry that has gone unused for the longest time."),
    ("pca", "principal component analysis", "math", "An orthogonal linear projection finding the directions of maximum variance in high-dimensional data."),
    ("svd", "singular value decomposition", "math", "A matrix factorization A = U Σ V^T decomposing any matrix into orthogonal singular vectors and singular values."),
    ("fft", "fast fourier transform", "math", "An O(n log n) algorithm computing the discrete Fourier transform of a signal."),
    ("svm", "support vector machine", "ai", "A supervised maximum-margin classifier separating classes with an optimal hyperplane or kernel."),
    ("knn", "k-nearest neighbors", "ai", "A non-parametric algorithm classifying or regressing inputs by aggregating their k closest training points."),
    ("cad", "computer-aided design", "engineering", "Software for creating, modifying, analyzing, and simulating 2D/3D mechanical and physical designs."),
    ("eda", "electronic design automation", "engineering", "Software tools for designing, simulating, and laying out electronic circuits and PCBs."),
    ("pcb", "printed circuit board", "engineering", "A laminated board mechanically supporting and electrically connecting electronic components via copper traces."),
    ("fea", "finite element analysis", "engineering", "Numerical simulation solving physical PDEs (stress, heat, fluid flow) over discretized 3D meshes."),
    ("pid", "proportional-integral-derivative controller", "robotics", "A closed-loop feedback controller combining proportional, integral, and derivative error terms."),
    ("ros", "robot operating system", "robotics", "An open-source middleware and tool ecosystem for robot software, sensors, and actuators."),
    ("slam", "simultaneous localization and mapping", "robotics", "Constructing a map of an unknown environment while simultaneously estimating a robot's pose within it."),
    ("ik", "inverse kinematics", "robotics", "Computing robot joint angles required to place an end-effector at a desired 3D pose."),
    ("fk", "forward kinematics", "robotics", "Computing end-effector 3D pose from given robot joint angles and link geometry."),
    ("cegis", "counterexample-guided inductive synthesis", "ai", "An iterative synthesis loop that induces candidate programs/motifs from counterexamples uncovered by a verifier."),
    ("dna", "deoxyribonucleic acid", "biology", "The double-stranded nucleic acid molecule encoding genetic instructions for the development and functioning of living organisms."),
    ("rna", "ribonucleic acid", "biology", "A single-stranded nucleic acid essential for coding, decoding, regulation, and expression of genes."),
    ("atp", "adenosine triphosphate", "biology", "The primary energy-carrying molecule powering cellular metabolism."),
    ("gps", "global positioning system", "technology", "A satellite-based radionavigation system providing geolocation and time synchronization anywhere on Earth."),
    ("vpn", "virtual private network", "networking", "An encrypted network tunnel extending private network security across public infrastructure."),
    ("tls", "transport layer security", "networking", "A cryptographic protocol providing privacy, authentication, and data integrity over computer networks."),
    ("ssl", "secure sockets layer", "networking", "The predecessor cryptographic transport protocol to TLS."),
    ("wasm", "webassembly", "software", "A portable binary instruction format enabling near-native execution speed in web browsers and edge runtimes."),
    ("jit", "just-in-time compilation", "software", "Compiling bytecode or intermediate code to native machine instructions at runtime."),
    ("oop", "object-oriented programming", "software", "A programming paradigm organizing software around encapsulated objects, methods, and interfaces."),
    ("tdd", "test-driven development", "software", "A software development workflow writing failing automated tests before implementing minimal code to pass them."),
    ("cors", "cross-origin resource sharing", "software", "An HTTP header mechanism controlling which external web origins may access resources on a server."),
    ("lora", "low-rank adaptation", "ai", "A parameter-efficient fine-tuning method injecting trainable low-rank matrix decompositions into frozen weights."),
    ("rag", "retrieval-augmented generation", "ai", "Grounding model outputs by retrieving relevant external knowledge or documents at inference time."),
    ("moe", "mixture of experts", "ai", "A sparse neural architecture routing each input through a learned subset of specialized expert subnetworks."),
    ("mcts", "monte carlo tree search", "ai", "A heuristic best-first tree search algorithm combining random/policy rollouts with upper confidence bounds."),
    ("dqn", "deep q-network", "ai", "A deep reinforcement learning algorithm approximating action-value functions Q(s,a) with neural networks."),
    ("sac", "soft actor-critic", "ai", "An off-policy maximum-entropy actor-critic reinforcement learning algorithm for continuous control."),
    ("cot", "chain of thought", "ai", "Explicit intermediate step-by-step reasoning traces produced before emitting a final answer."),
    ("usb", "universal serial bus", "computing", "An industry standard for cables, connectors, power delivery, and serial data communication."),
    ("led", "light-emitting diode", "electronics", "A semiconductor device that emits light when electric current passes through it."),
    ("mri", "magnetic resonance imaging", "medicine", "A medical imaging technique using strong magnetic fields and radio waves to visualize internal anatomy."),
]


def matches_acronym(phrase: str, acr: str) -> bool:
    words = [w for w in re.split(r"[\s-]+", phrase) if w]
    acr_l = acr.lower()
    if len(words) < 2 or len(acr_l) < 2 or len(acr_l) > 6:
        return False
    initials = "".join(w[0].lower() for w in words)
    if initials == acr_l:
        return True
    # Allow skipping small prepositions ("of", "for", "and", "the", "in")
    content_initials = "".join(w[0].lower() for w in words if w.lower() not in {"of", "for", "and", "the", "in", "to", "on", "a", "an"})
    return content_initials == acr_l


def main() -> None:
    t0 = time.perf_counter()
    artifacts_dir = Path(os.path.expanduser("~/work/dick-artifacts"))
    sqlite_path = artifacts_dir / "dick_knowledge_v1.sqlite"

    counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    def_samples: dict[tuple[str, str], str] = {}

    if sqlite_path.exists():
        conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        cur = conn.execute("SELECT name, definition FROM concepts WHERE length(definition) > 20")
        for name, defn in cur:
            text = f"{name} {defn}"
            for m in PAREN_ACR_RE.finditer(text):
                phrase, acr = m.group(1).strip(), m.group(2).strip()
                if matches_acronym(phrase, acr):
                    key = acr.lower()
                    exp = phrase.lower()
                    counts[key][exp] += 1
                    if (key, exp) not in def_samples:
                        def_samples[(key, exp)] = defn[:260]
        conn.close()

    acronyms: dict[str, dict[str, Any]] = {}
    # 1. Mined corpus acronyms (high precision: support >= 3)
    for key, ctr in counts.items():
        if len(key) < 2 or key in {"in", "or", "is", "as", "at", "by", "to", "of", "on", "an", "be", "it", "us", "am", "pm", "no", "so", "do", "go"}:
            continue
        exp, sup = ctr.most_common(1)[0]
        if sup >= 3:
            acronyms[key] = {
                "acronym": key.upper(),
                "expansion": exp,
                "category": "mined-kg",
                "definition": def_samples.get((key, exp), f"{key.upper()} stands for {exp}."),
                "support": int(sup),
                "source": "mined-wikipedia-openalex-wordnet",
            }

    # 2. Overlay core ML/AI/CS/Robotics/Engineering acronyms with crisp definitions
    for key, exp, cat, defn in CORE_ACRONYMS:
        acronyms[key] = {
            "acronym": key.upper(),
            "expansion": exp,
            "category": cat,
            "definition": defn,
            "support": max(100, int(acronyms.get(key, {}).get("support", 0))),
            "source": "core-technical-ontology",
        }

    out_path = artifacts_dir / "dick_acronyms_v1.json"
    out_path.write_text(json.dumps({"version": 1, "count": len(acronyms), "acronyms": acronyms}, ensure_ascii=False), encoding="utf-8")
    print(f"[acronyms] Mined & compiled {len(acronyms):,} acronyms in {time.perf_counter()-t0:.2f}s -> {out_path}")
    for sample_k in ["nn", "cnn", "rnn", "llm", "rlvr", "grpo", "tf", "api", "crud", "dna", "nasa", "un", "eu", "gdp"]:
        if sample_k in acronyms:
            a = acronyms[sample_k]
            print(f"  {a['acronym']:6s} -> {a['expansion']} ({a['source']})")


if __name__ == "__main__":
    main()
