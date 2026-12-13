"""neurosymbolic-harness — Unified omni-modal neurosymbolic harness."""

from .encoders import (
    encode_omni_input,
    from_conversation,
    from_image_tensor,
    from_kinematic_graph,
    from_parse_tree,
    from_saccade_graph,
    from_token_string,
    from_ux_graph,
    from_video_frames,
    from_world_state,
    parse_sentence_to_tree,
)
from .expr import evaluate_expr, fill_template, parse_expr, resolve_path
from .graph import (
    GraphEdge,
    GraphNode,
    OmniGraph,
    compose_graphs,
    compute_spectral_effective_rank,
    cosine_similarity,
    hash_string,
    hash_text_embedding,
    l2_normalize,
)
from .harness import NeurosymbolicHarness
from .library import SubgraphLibrary, create_builtin_motifs
from .materialize import inspect_architecture, materialize_to_python
from .neural import LowRankAnnIndex, LowRankTypedAssociator, fit_vector_dim
from .planner import MotifMatch, WorldDynamicsModel, coarsen_graph, decode_motif_match, match_motifs, plan_coarse, plan_multi_step
from .torch_bridge import build_torch_associator
from .variants import VARIANT_SPECS, create_variant

__all__ = [
    "OmniGraph",
    "GraphNode",
    "GraphEdge",
    "compose_graphs",
    "compute_spectral_effective_rank",
    "cosine_similarity",
    "hash_string",
    "hash_text_embedding",
    "l2_normalize",
    "parse_expr",
    "evaluate_expr",
    "fill_template",
    "resolve_path",
    "from_conversation",
    "from_image_tensor",
    "from_kinematic_graph",
    "from_parse_tree",
    "from_saccade_graph",
    "from_token_string",
    "from_ux_graph",
    "from_video_frames",
    "from_world_state",
    "parse_sentence_to_tree",
    "encode_omni_input",
    "LowRankAnnIndex",
    "LowRankTypedAssociator",
    "fit_vector_dim",
    "SubgraphLibrary",
    "create_builtin_motifs",
    "MotifMatch",
    "WorldDynamicsModel",
    "match_motifs",
    "coarsen_graph",
    "decode_motif_match",
    "plan_coarse",
    "plan_multi_step",
    "NeurosymbolicHarness",
    "build_torch_associator",
    "inspect_architecture",
    "materialize_to_python",
    "VARIANT_SPECS",
    "create_variant",
]
