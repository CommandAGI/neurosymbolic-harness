"""Unified ``NeurosymbolicHarness`` — Python runtime (exact wire-compatible mirror of ``ts/src/harness.ts``)."""
from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from .encoders import encode_omni_input
from .graph import GraphNode, OmniGraph
from .library import SubgraphLibrary
from .neural import LowRankTypedAssociator
from .planner import MotifMatch, coarsen_graph, match_motifs, plan_coarse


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
        confidence_threshold: float = 0.45,
        max_plan_steps: int = 1,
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
        self.embed_node_fn = embed_node_fn
        self.score_pair_fn = score_pair_fn
        self.backstop = backstop
        self._step = 0

        if isinstance(associator, LowRankTypedAssociator):
            self.associator = associator
        elif isinstance(associator, dict):
            self.associator = LowRankTypedAssociator.from_json(associator)
        else:
            self.associator = LowRankTypedAssociator(dim=dim, rank=rank, hops=hops, assoc_threshold=assoc_threshold)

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
        include_graphs: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        graph = encode_omni_input(inp, dim=self.associator.dim)

        if self.embed_node_fn is not None:
            for node in graph.nodes():
                ext = self.embed_node_fn(node)
                if ext is not None:
                    node.vec = [float(x) for x in ext]

        embeddings = self.associator.propagate(graph)
        assoc_added = self.associator.discover_associations(graph, embeddings, score_pair_fn=self.score_pair_fn)
        refined = self.associator.propagate(graph, custom_hops=1) if assoc_added > 0 else embeddings

        modes = output_modes
        if modes is None and isinstance(inp, dict):
            modes = inp.get("outputModes") or inp.get("output_modes")

        matches = match_motifs(graph, self.library, refined, output_modes=modes)
        coarse = coarsen_graph(graph, matches)
        outputs = plan_coarse(coarse, self.associator, max_steps=max_steps or self.max_plan_steps, min_score=min_score)

        source = "neurosymbolic" if outputs else "none"
        primary = outputs[0] if outputs else None

        if (primary is None or primary["score"] < self.confidence_threshold) and self.backstop is not None:
            fb = self.backstop({"input": inp, "graph": graph, "coarse": coarse, "bestScore": primary["score"] if primary else 0.0})
            if fb is not None:
                primary = fb
                outputs = [fb]
                source = "backstop"

        self._step += 1
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = {
            "graph": graph,
            "embeddings": refined,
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
                "fine": graph.effective_rank_stats(),
                "coarse": coarse["rankMetrics"],
                "associationsAdded": assoc_added,
                "matchedMotifs": [
                    {"motifId": m.motif["id"], "motifName": m.motif["name"], "outputKind": m.motif["output"]["kind"], "score": m.score}
                    for m in matches[:8]
                ],
            },
            "trace": trace,
        }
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
        top_match: MotifMatch | None = trace.get("topMatch")
        updated = None
        if top_match is not None:
            updated = self.library.record_outcome(
                top_match.motif["id"],
                success=success,
                reward=r,
                observed_embedding=top_match.pooled_embedding,
            )
            bound_set = set(top_match.node_ids)
            graph: OmniGraph = trace["graph"]
            embs: dict[str, list[float]] = trace["embeddings"]
            for e in graph.edges():
                if e.type == "neural_assoc" and e.src in bound_set and e.dst in bound_set:
                    a = embs.get(e.src)
                    b = embs.get(e.dst)
                    if a and b:
                        self.associator.update_association_pair(a, b, r, lr)

        out: dict[str, Any] = {"updatedMotif": updated}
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
            "version": 1,
            "id": self.id,
            "name": self.name,
            "step": self._step,
            "confidenceThreshold": self.confidence_threshold,
            "associator": self.associator.to_json(),
            "library": self.library.to_json(),
        }

    @classmethod
    def restore(cls, snap: dict[str, Any], **kwargs: Any) -> NeurosymbolicHarness:
        h = cls(
            harness_id=snap.get("id", "neurosymbolic-1.0"),
            name=snap.get("name", "Unified Neurosymbolic Harness"),
            confidence_threshold=float(snap.get("confidenceThreshold", 0.45)),
            associator=LowRankTypedAssociator.from_json(snap["associator"]),
            library=SubgraphLibrary.from_json(snap["library"]),
            **kwargs,
        )
        h._step = int(snap.get("step", 0))
        return h
