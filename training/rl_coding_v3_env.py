#!/usr/bin/env python3
"""
RLVR v3 Expanded 14-Stack x 18-Operator Compositional Coding, ML, RL, GNN, Systems & DevOps Environment.

Stacks (`inherit` + 13 concrete):
  - Web/Frontend : nextjs, express, fastapi, flask, react
  - ML/DL/RL/GNN : tensorflow, pytorch, numpy, sklearn
  - Data/Systems : pandas, sql, go, rust, bash

Compositional Capability Operators (18):
  Web/DevOps (8): hello_world, crud_api, frontend_ui, search_filter, persistence_sqlite, auth_token, dockerfile, unit_tests
  ML/DL/RL   (9): ml_mlp, ml_cnn, ml_rnn, ml_transformer, ml_autoencoder, ml_gnn, ml_rl_agent, ml_regularization, ml_train_eval
  Data/Sys   (1): data_or_cli

Supports full multi-turn continuation ("now dockerize it", "add unit tests for it",
"make it a GNN instead", "add dropout", "convert to pytorch", "make it a note CRUD API and frontend").
"""
from __future__ import annotations

import ast
import random
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl_coding_v2_env import OOD_ENTITIES, OOD_ML_TASKS, TRAIN_ENTITIES, TRAIN_ML_TASKS

FRAMEWORKS_V3 = [
    "inherit",
    "nextjs",
    "express",
    "fastapi",
    "flask",
    "react",
    "tensorflow",
    "pytorch",
    "numpy",
    "sklearn",
    "pandas",
    "sql",
    "go",
    "rust",
    "bash",
]

CAPABILITIES_V3 = [
    "hello_world",
    "crud_api",
    "frontend_ui",
    "search_filter",
    "persistence_sqlite",
    "auth_token",
    "dockerfile",
    "unit_tests",
    "ml_mlp",
    "ml_cnn",
    "ml_rnn",
    "ml_transformer",
    "ml_autoencoder",
    "ml_gnn",
    "ml_rl_agent",
    "ml_regularization",
    "ml_train_eval",
    "data_or_cli",
]


@dataclass
class ProjectStateV3:
    framework: str = "none"
    entity: str = ""
    plural: str = ""
    fields: list[str] = field(default_factory=lambda: ["title", "content"])
    capabilities: set[str] = field(default_factory=set)

    def to_feature_vec(self) -> list[float]:
        # 15 (none + 14 concrete) + 18 caps + 1 has_entity = 34 dims
        fw_list = ["none"] + FRAMEWORKS_V3[1:]
        fw_oh = [1.0 if self.framework == fw else 0.0 for fw in fw_list]
        cap_oh = [1.0 if c in self.capabilities else 0.0 for c in CAPABILITIES_V3]
        return fw_oh + cap_oh + [1.0 if self.entity else 0.0]


@dataclass
class CodingEpisodeV3:
    prompt: str
    prior_state: ProjectStateV3
    target_framework: str
    target_fw_action: int
    target_entity: str
    target_plural: str
    target_fields: list[str]
    target_caps: set[str]
    is_multiturn: bool
    domain: str  # "web" | "ml" | "systems"


def sample_coding_v3_episode(rng: random.Random, *, ood: bool = False) -> CodingEpisodeV3:
    roll = rng.random()

    # ── 1. ML / DL / GNN / RL Domain (40%) ──
    if roll < 0.40:
        fw = rng.choice(["tensorflow", "pytorch", "numpy", "sklearn"])
        task = rng.choice(OOD_ML_TASKS if ood else TRAIN_ML_TASKS)
        is_mt = rng.random() < 0.40

        if fw in ("tensorflow", "pytorch"):
            arch_choices = ["ml_mlp", "ml_cnn", "ml_rnn", "ml_transformer", "ml_autoencoder"]
            if fw == "pytorch":
                arch_choices += ["ml_gnn", "ml_rl_agent"]
            arch = rng.choice(arch_choices)
            has_reg = rng.random() < 0.40 and arch not in ("ml_autoencoder", "ml_rl_agent")
            has_train = rng.random() < 0.65
            has_tests = rng.random() < 0.15
            caps = {arch}
            if has_reg:
                caps.add("ml_regularization")
            if has_train:
                caps.add("ml_train_eval")
            if has_tests:
                caps.add("unit_tests")

            if is_mt:
                mt_kind = rng.choice(["add_reg", "add_train", "add_tests", "convert_fw", "switch_arch"])
                if mt_kind == "add_reg":
                    base = {arch, "ml_train_eval"} if has_train else {arch}
                    prompt = rng.choice(["add dropout and batch norm to it", "add dropout to it", "add batch normalization to it"])
                    return CodingEpisodeV3(prompt, ProjectStateV3(framework=fw, capabilities=set(base)), fw, 0, "model", "models", ["x", "y"], set(base) | {"ml_regularization"}, True, "ml")
                if mt_kind == "add_train":
                    base = {arch} | ({"ml_regularization"} if has_reg else set())
                    prompt = rng.choice(["now add a training loop to it", "add training and evaluation loop to it"])
                    return CodingEpisodeV3(prompt, ProjectStateV3(framework=fw, capabilities=set(base)), fw, 0, "model", "models", ["x", "y"], set(base) | {"ml_train_eval"}, True, "ml")
                if mt_kind == "add_tests":
                    base = {arch, "ml_train_eval"}
                    prompt = rng.choice(["now add unit tests for it", "write pytest unit tests for it"])
                    return CodingEpisodeV3(prompt, ProjectStateV3(framework=fw, capabilities=set(base)), fw, 0, "model", "models", ["x", "y"], set(base) | {"unit_tests"}, True, "ml")
                if mt_kind == "convert_fw" and arch not in ("ml_gnn", "ml_rl_agent"):
                    other = "pytorch" if fw == "tensorflow" else "tensorflow"
                    base = {arch} | ({"ml_regularization"} if has_reg else set()) | ({"ml_train_eval"} if has_train else set())
                    prompt = rng.choice([f"now convert it to {fw}", f"rewrite it in {fw}", f"port it to {fw}"])
                    return CodingEpisodeV3(prompt, ProjectStateV3(framework=other, capabilities=set(base)), fw, FRAMEWORKS_V3.index(fw), "model", "models", ["x", "y"], set(base), True, "ml")
                # switch_arch
                prior_arch = "ml_mlp" if arch != "ml_mlp" else "ml_cnn"
                amap = {
                    "ml_mlp": "make it a feedforward neural network mlp instead",
                    "ml_cnn": "make it a convolutional neural network cnn for images instead",
                    "ml_rnn": "change it to an lstm recurrent neural network instead",
                    "ml_transformer": "upgrade it to a multi-head attention transformer instead",
                    "ml_autoencoder": "turn it into an autoencoder instead",
                    "ml_gnn": "make it a graph neural network gnn instead",
                    "ml_rl_agent": "turn it into a reinforcement learning policy gradient agent instead",
                }
                return CodingEpisodeV3(amap[arch], ProjectStateV3(framework=fw, capabilities={prior_arch, "ml_train_eval"}), fw, 0, "model", "models", ["x", "y"], {arch, "ml_train_eval"}, True, "ml")

            anames = {
                "ml_mlp": rng.choice(["neural network", "mlp neural network", "feedforward neural network"]),
                "ml_cnn": rng.choice(["cnn", "convolutional neural network", "image classifier cnn"]),
                "ml_rnn": rng.choice(["lstm", "rnn sequence model", "recurrent neural network"]),
                "ml_transformer": rng.choice(["transformer model", "multi-head self-attention transformer"]),
                "ml_autoencoder": rng.choice(["autoencoder", "neural autoencoder"]),
                "ml_gnn": rng.choice(["graph neural network gnn", "message passing gnn"]),
                "ml_rl_agent": rng.choice(["reinforcement learning policy gradient agent", "grpo rl agent"]),
            }
            reg_s = rng.choice([" with dropout", " with dropout and batch norm", " with batch normalization"]) if "ml_regularization" in caps else ""
            tr_s = rng.choice([" with a training loop", " and train it"]) if "ml_train_eval" in caps else ""
            tst_s = " and unit tests" if "unit_tests" in caps else ""
            verb = rng.choice(["can you make a", "write a", "build a", "implement a", "create a"])
            fw_s = rng.choice(["tensorflow", "tensorflow keras"]) if fw == "tensorflow" else "pytorch"
            return CodingEpisodeV3(f"{verb} {anames[arch]} in {fw_s} for {task}{reg_s}{tr_s}{tst_s}", ProjectStateV3(), fw, FRAMEWORKS_V3.index(fw), "model", "models", ["x", "y"], caps, False, "ml")

        if fw == "numpy":
            p = rng.choice([f"write a neural network from scratch in numpy for {task}", "implement a feedforward mlp neural network in pure numpy"])
            return CodingEpisodeV3(p, ProjectStateV3(), "numpy", FRAMEWORKS_V3.index("numpy"), "model", "models", ["x", "y"], {"ml_mlp", "ml_train_eval"}, False, "ml")

        p = rng.choice([f"build a neural network classifier in sklearn for {task}", f"train an mlp classifier using scikit-learn sklearn for {task}"])
        return CodingEpisodeV3(p, ProjectStateV3(), "sklearn", FRAMEWORKS_V3.index("sklearn"), "model", "models", ["x", "y"], {"ml_mlp", "ml_train_eval"}, False, "ml")

    # ── 2. Systems, Data, React, SQL, Go, Rust, Bash Domain (22%) ──
    if roll < 0.62:
        fw = rng.choice(["pandas", "sql", "go", "rust", "bash", "react"])
        entity, plural, fields = rng.choice(OOD_ENTITIES if ood else TRAIN_ENTITIES)
        if fw == "pandas":
            p = rng.choice(["write a pandas data cleaning and groupby aggregation pipeline", "build a pandas dataframe pipeline to fill missing values and summarize"])
            return CodingEpisodeV3(p, ProjectStateV3(), "pandas", FRAMEWORKS_V3.index("pandas"), "dataset", "datasets", ["group", "value"], {"data_or_cli"}, False, "systems")
        if fw == "sql":
            p = rng.choice([f"write a sql analytics query with window functions for {plural}", f"create a sql schema and aggregation query for {plural} table"])
            return CodingEpisodeV3(p, ProjectStateV3(), "sql", FRAMEWORKS_V3.index("sql"), entity, plural, list(fields), {"data_or_cli"}, False, "systems")
        if fw == "go":
            caps = {"crud_api"} if rng.random() < 0.7 else {"hello_world"}
            p = f"write a go http {entity} crud api server" if "crud_api" in caps else "write a go http hello world server"
            return CodingEpisodeV3(p, ProjectStateV3(), "go", FRAMEWORKS_V3.index("go"), entity, plural, list(fields), caps, False, "systems")
        if fw == "rust":
            caps = {"data_or_cli"}
            p = rng.choice([f"write a rust cli tool to manage {plural}", f"build a rust command line parser and json processor for {plural}"])
            return CodingEpisodeV3(p, ProjectStateV3(), "rust", FRAMEWORKS_V3.index("rust"), entity, plural, list(fields), caps, False, "systems")
        if fw == "bash":
            p = rng.choice(["write a bash backup and log rotation script", "create a bash automation script to archive and verify files"])
            return CodingEpisodeV3(p, ProjectStateV3(), "bash", FRAMEWORKS_V3.index("bash"), "file", "files", ["path", "size"], {"data_or_cli"}, False, "systems")
        # react component
        p = rng.choice([f"build a react interactive {entity} list component with add and delete", f"create a react {entity} frontend component"])
        return CodingEpisodeV3(p, ProjectStateV3(), "react", FRAMEWORKS_V3.index("react"), entity, plural, list(fields), {"frontend_ui"}, False, "systems")

    # ── 3. Web / Full-Stack + Docker + Unit Tests Domain (38%) ──
    entity, plural, fields = rng.choice(OOD_ENTITIES if ood else TRAIN_ENTITIES)
    fw = rng.choice(["nextjs", "express", "fastapi", "flask"])
    fw_l = rng.choice(["nextjs", "next.js"]) if fw == "nextjs" else fw
    is_mt = rng.random() < 0.48
    mode = rng.choice(["hello", "crud", "crud_ui", "crud_ui_search", "crud_sqlite", "crud_auth", "crud_full", "crud_docker"])

    cmap = {
        "hello": {"hello_world"},
        "crud": {"crud_api"},
        "crud_ui": {"crud_api", "frontend_ui"},
        "crud_ui_search": {"crud_api", "frontend_ui", "search_filter"},
        "crud_sqlite": {"crud_api", "persistence_sqlite"},
        "crud_auth": {"crud_api", "auth_token"},
        "crud_full": {"crud_api", "frontend_ui", "search_filter", "persistence_sqlite"},
        "crud_docker": {"crud_api", "dockerfile"},
    }
    caps = set(cmap[mode])

    if is_mt and mode != "hello":
        if rng.random() < 0.55:
            prior = ProjectStateV3(framework=fw, capabilities={"hello_world"})
            tmap = {
                "crud": f"make it offer a simple {entity} crud api",
                "crud_ui": f"make it offer a simpler {entity} taking crud api and a {entity} app frontend",
                "crud_ui_search": f"make it a {entity} crud api with a frontend and search filter",
                "crud_sqlite": f"make it a {entity} crud api backed by sqlite database persistence",
                "crud_auth": f"make it a {entity} crud api with bearer token auth",
                "crud_full": f"make it a full {entity} crud api with frontend ui, search filter, and sqlite persistence",
                "crud_docker": f"make it a dockerized {entity} crud api with a dockerfile",
            }
            return CodingEpisodeV3(tmap[mode], prior, fw, 0, entity, plural, list(fields), caps, True, "web")
        else:
            base = {"crud_api", "frontend_ui"} if rng.random() < 0.5 else {"crud_api"}
            prior = ProjectStateV3(framework=fw, entity=entity, plural=plural, fields=list(fields), capabilities=set(base))
            addon = rng.choice(["search_filter", "persistence_sqlite", "auth_token", "search_and_sqlite", "dockerfile", "unit_tests", "docker_and_tests"])
            amap = {
                "search_filter": ({"search_filter"}, "now add search filter to it"),
                "persistence_sqlite": ({"persistence_sqlite"}, "now persist it to sqlite database"),
                "auth_token": ({"auth_token"}, "now add bearer token authentication to it"),
                "search_and_sqlite": ({"search_filter", "persistence_sqlite"}, "now add search filter and sqlite persistence to it"),
                "dockerfile": ({"dockerfile"}, "now dockerize it with a dockerfile"),
                "unit_tests": ({"unit_tests"}, "now add unit tests for it"),
                "docker_and_tests": ({"dockerfile", "unit_tests"}, "now dockerize it and add unit tests"),
            }
            add_caps, prompt = amap[addon]
            return CodingEpisodeV3(prompt, prior, fw, 0, entity, plural, list(fields), set(base) | add_caps, True, "web")

    verb = rng.choice(["write a", "build a", "create a", "can you make a"])
    smap = {
        "hello": f"{verb} {fw_l} hello world server",
        "crud": f"{verb} {fw_l} {entity} crud api",
        "crud_ui": f"{verb} {fw_l} {entity} crud api and {entity} app frontend",
        "crud_ui_search": f"{verb} {fw_l} {entity} crud api, frontend ui, and search filter",
        "crud_sqlite": f"{verb} {fw_l} {entity} crud api with sqlite database persistence",
        "crud_auth": f"{verb} {fw_l} {entity} crud api protected with bearer token auth",
        "crud_full": f"{verb} {fw_l} {entity} crud api with frontend ui, search filter, and sqlite persistence",
        "crud_docker": f"{verb} dockerized {fw_l} {entity} crud api with a dockerfile",
    }
    return CodingEpisodeV3(smap[mode], ProjectStateV3(), fw, FRAMEWORKS_V3.index(fw), entity, plural, list(fields), caps, False, "web")
