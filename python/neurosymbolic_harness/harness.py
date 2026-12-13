"""Unified ``NeurosymbolicHarness`` — Python runtime with persistent world state,
multi-step counterfactual planning, strict credit assignment, and honest FLOP/rank telemetry."""
from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from .encoders import encode_omni_input
from .graph import GraphNode, OmniGraph, compose_graphs
from .library import SubgraphLibrary
from .neural import LowRankTypedAssociator
from .planner import MotifMatch, WorldDynamicsModel, coarsen_graph, match_motifs, plan_coarse, plan_multi_step


class NeurosymbolicHarness:
    def __init__(
        self,
        *,
        harness_id: str = "neurosymbolic-1.0",
        name: str = "Unified Neurosymbolic Harness",
        dim: int = 32,
        rank: int = 8,
        hops: int = 2,
        assoc_threshold: float = 0.35,
        neural_weight: float = 1.0,
        confidence_threshold: float = 0.45,
        max_plan_steps: int = 1,
        persistent_world: bool = False,
        default_horizon: int = 1,
        beam_width: int = 4,
        auto_induce: bool = True,
        library: SubgraphLibrary | dict[str, Any] | None = None,
        associator: LowRankTypedAssociator | dict[str, Any] | None = None,
        embed_node_fn: Callable[[GraphNode], Sequence[float] | None] | None = None,
        score_pair_fn: Callable[[GraphNode, GraphNode], float | None] | None = None,
        backstop: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> None:
        self.id = harness_id
        self.name = name
        self.confidence_threshold = confidence_threshold
        self.max_plan_steps = max_plan_steps
        self.persistent_world = persistent_world
        self.default_horizon = default_horizon
        self.beam_width = beam_width
        self.auto_induce = auto_induce
        self.embed_node_fn = embed_node_fn
        self.score_pair_fn = score_pair_fn
        self.backstop = backstop
        self._world_state: OmniGraph | None = None
        self._step = 0

        if isinstance(associator, LowRankTypedAssociator):
            self.associator = associator
        elif isinstance(associator, dict):
            self.associator = LowRankTypedAssociator.from_json(associator)
        else:
            self.associator = LowRankTypedAssociator(
                dim=dim, rank=rank, hops=hops, assoc_threshold=assoc_threshold, neural_weight=neural_weight
            )

        self.dynamics = WorldDynamicsModel(self.associator)
        eff_dim = self.associator.dim
        if isinstance(library, SubgraphLibrary):
            self.library = library
        elif isinstance(library, dict):
            self.library = SubgraphLibrary.from_json(library)
        else:
            self.library = SubgraphLibrary(dim=eff_dim)

    @property
    def step_count(self) -> int:
        return self._step

    def decide(
        self,
        inp: OmniGraph | dict[str, Any],
        *,
        output_modes: Sequence[str] | None = None,
        max_steps: int | None = None,
        min_score: float = 0.2,
        goal_predicate: Callable[[OmniGraph], bool] | None = None,
        horizon: int | None = None,
        beam_width: int | None = None,
        include_graphs: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        encoded = encode_omni_input(inp, dim=self.associator.dim)
        graph = (
            compose_graphs([(None, self._world_state.clone()), (None, encoded)], graph_id="omni_recurrent")
            if (self.persistent_world and self._world_state is not None)
            else encoded
        )

        if self.embed_node_fn is not None:
            for node in graph.nodes():
                ext = self.embed_node_fn(node)
                if ext is not None:
                    node.vec = [float(x) for x in ext]

        embeddings, mp_flops = self.associator.propagate_with_stats(graph)
        assoc_stats = self.associator.discover_associations(graph, embeddings, score_pair_fn=self.score_pair_fn)
        refined = embeddings
        if assoc_stats["added"] > 0 and self.associator.neural_weight > 0:
            refined, ref_flops = self.associator.propagate_with_stats(
                graph,
                custom_hops=1,
                initial_embeddings=embeddings,
                only_edge_types={"neural_assoc"},
            )
            mp_flops += ref_flops

        modes = output_modes
        if modes is None and isinstance(inp, dict):
            modes = inp.get("outputModes") or inp.get("output_modes")

        matches = match_motifs(graph, self.library, refined, output_modes=modes, neural_weight=self.associator.neural_weight)
        coarse = coarsen_graph(graph, matches, refined)

        cf_plan = None
        if goal_predicate is not None:
            cf_plan = plan_multi_step(
                initial_graph=graph,
                library=self.library,
                associator=self.associator,
                goal_predicate=goal_predicate,
                horizon=max(2, horizon or self.default_horizon),
                beam_width=beam_width or self.beam_width,
                output_modes=modes,
            )
            outputs = cf_plan["steps"] or plan_coarse(coarse, self.associator, max_steps=max_steps or self.max_plan_steps, min_score=min_score)
        else:
            outputs = plan_coarse(coarse, self.associator, max_steps=max_steps or self.max_plan_steps, min_score=min_score)

        source = "neurosymbolic" if outputs else "none"
        primary = outputs[0] if outputs else None
        executed_match: MotifMatch | None = (
            next((m for m in matches if m.motif["id"] == primary["motifId"]), matches[0] if matches else None)
            if (source == "neurosymbolic" and primary is not None)
            else None
        )

        if (primary is None or primary["score"] < self.confidence_threshold) and self.backstop is not None:
            fb = self.backstop({"input": inp, "graph": graph, "coarse": coarse, "bestScore": primary["score"] if primary else 0.0})
            if fb is not None:
                primary = fb
                outputs = [fb]
                source = "backstop"
                executed_match = None

        if self.persistent_world:
            self._world_state = self.dynamics.predict_next_state(graph, executed_match)[0] if executed_match is not None else graph.clone()

        readout_flops = sum(int(o.get("readoutFlops", 0)) for o in outputs)
        fine_stats = graph.effective_rank_stats()
        total_flops = mp_flops + assoc_stats["projectionFlops"] + assoc_stats["associationFlops"] + readout_flops

        self._step += 1
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = {
            "graph": graph,
            "embeddings": refined,
            "source": source,
            "executedMatch": executed_match,
            "topMatch": matches[0] if matches else None,
            "output": primary,
            "step": self._step,
        }
        res: dict[str, Any] = {
            "output": primary,
            "outputs": outputs,
            "source": source,
            "confidence": primary["score"] if primary else 0.0,
            "latencyMs": latency_ms,
            "telemetry": {
                "fine": fine_stats,
                "coarse": coarse["metrics"],
                "flops": {
                    "messagePassingFlops": mp_flops,
                    "projectionFlops": assoc_stats["projectionFlops"],
                    "associationFlops": assoc_stats["associationFlops"],
                    "readoutFlops": readout_flops,
                    "totalFlops": total_flops,
                    "denseAttentionReferenceFlops": 4 * fine_stats["nodeCount"] * fine_stats["nodeCount"] * self.associator.dim + 8 * fine_stats["nodeCount"] * self.associator.dim * self.associator.dim,
                    "annCandidatesEvaluated": assoc_stats["candidatesEvaluated"],
                    "exhaustivePairsWouldBe": assoc_stats["exhaustivePairs"],
                },
                "associationsAdded": assoc_stats["added"],
                "matchedMotifs": [
                    {"motifId": m.motif["id"], "motifName": m.motif["name"], "outputKind": m.motif["output"]["kind"], "score": m.score, "uncertainty": m.uncertainty}
                    for m in matches[:8]
                ],
            },
            "trace": trace,
        }
        if cf_plan is not None:
            res["plan"] = cf_plan
        if include_graphs:
            res["graph"] = graph
            res["coarse"] = coarse
        return res

    def learn(
        self,
        trace: dict[str, Any],
        *,
        success: bool,
        reward: float | None = None,
        lr: float = 0.06,
        induce: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        r = reward if reward is not None else (1.0 if success else -0.75)
        src = trace.get("source", "neurosymbolic")
        executed: MotifMatch | None = trace.get("executedMatch") if src == "neurosymbolic" else None
        updated = None
        if executed is not None:
            updated = self.library.record_outcome(
                executed.motif["id"],
                success=success,
                reward=r,
                observed_embedding=executed.pooled_embedding,
            )
            bound_set = set(executed.node_ids)
            graph: OmniGraph = trace["graph"]
            embs: dict[str, list[float]] = trace["embeddings"]
            for e in graph.edges():
                if e.type == "neural_assoc" and e.src in bound_set and e.dst in bound_set:
                    a = embs.get(e.src)
                    b = embs.get(e.dst)
                    if a and b:
                        self.associator.update_association_pair(a, b, r, lr)

        out: dict[str, Any] = {"updatedMotif": updated, "creditedSource": src}
        if induce and success:
            motif, merged = self.library.induce_motif(
                graph=trace["graph"],
                active_node_ids=induce["activeNodeIds"] if "activeNodeIds" in induce else induce["active_node_ids"],
                output=induce["output"],
                embeddings=trace["embeddings"],
                name=induce.get("name"),
                domain=induce.get("domain", "learned"),
                reward=r,
            )
            out["inducedMotif"] = {"motif": motif, "merged": merged}
        return out

    def snapshot(self) -> dict[str, Any]:
        return {
            "version": 2,
            "id": self.id,
            "name": self.name,
            "step": self._step,
            "confidenceThreshold": self.confidence_threshold,
            "persistentWorld": self.persistent_world,
            "defaultHorizon": self.default_horizon,
            "beamWidth": self.beam_width,
            "autoInduce": self.auto_induce,
            "associator": self.associator.to_json(),
            "library": self.library.to_json(),
        }

    @classmethod
    def restore(cls, snap: dict[str, Any], **kwargs: Any) -> NeurosymbolicHarness:
        h = cls(
            harness_id=snap.get("id", "neurosymbolic-1.0"),
            name=snap.get("name", "Unified Neurosymbolic Harness"),
            confidence_threshold=float(snap.get("confidenceThreshold", 0.45)),
            persistent_world=bool(snap.get("persistentWorld", False)),
            default_horizon=int(snap.get("defaultHorizon", 1)),
            beam_width=int(snap.get("beamWidth", 4)),
            auto_induce=bool(snap.get("autoInduce", True)),
            associator=LowRankTypedAssociator.from_json(snap["associator"]),
            library=SubgraphLibrary.from_json(snap["library"]),
            **kwargs,
        )
        h._step = int(snap.get("step", 0))
        return h
