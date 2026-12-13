"""Transparent illustrative cost arithmetic for dossier §02; not a benchmark.
Uses decimal MB and binary bit/byte conversions where specified.
"""
from math import ceil, log2
from dataclasses import dataclass
import json


def _nonnegative(*values):
    if any(v < 0 for v in values):
        raise ValueError('cost model inputs must be nonnegative')


def symbol_bits(vocabulary: int) -> int:
    if vocabulary < 1:
        raise ValueError('vocabulary must be positive')
    return (vocabulary - 1).bit_length()


@dataclass(frozen=True)
class LibraryBudget:
    concepts: int = 1_000_000
    edges_per_concept: int = 20
    metadata_bytes: int = 32
    embedding_dims: int = 128
    embedding_bytes_per_dim: int = 1
    edge_bytes: int = 16
    procedures: int = 100_000
    procedure_bytes: int = 1024

    def parts(self):
        _nonnegative(*self.__dict__.values())
        return {
            'concept_metadata': self.concepts * self.metadata_bytes,
            'embeddings': self.concepts * self.embedding_dims * self.embedding_bytes_per_dim,
            'edges': self.concepts * self.edges_per_concept * self.edge_bytes,
            'procedures': self.procedures * self.procedure_bytes,
        }

    def total(self):
        return sum(self.parts().values())


def dense_weight_flops(active_params: int, passes: int = 1) -> int:
    _nonnegative(active_params, passes)
    return 2 * active_params * passes


def low_rank_message_flops(edges: int, width: int, rank: int) -> int:
    _nonnegative(edges, width, rank)
    return 4 * edges * width * rank


def kv_bytes(layers: int, tokens: int, kv_heads: int, head_dim: int, element_bytes: int, batch: int = 1) -> int:
    _nonnegative(layers, tokens, kv_heads, head_dim, element_bytes, batch)
    return 2 * layers * tokens * kv_heads * head_dim * element_bytes * batch


def fast_weight_bytes(layers: int, heads: int, head_dim: int, element_bytes: int, batch: int = 1) -> int:
    _nonnegative(layers, heads, head_dim, element_bytes, batch)
    return layers * heads * head_dim ** 2 * element_bytes * batch


def break_even_calls(build_cost: float, baseline_cost: float, compiled_cost: float):
    """Invocation count to amortize build cost; same units for all costs.
    None means no savings per call. Does not model risk, storage, or varying tasks.
    """
    _nonnegative(build_cost, baseline_cost, compiled_cost)
    saving = baseline_cost - compiled_cost
    return ceil(build_cost / saving) if saving > 0 else None


def report():
    b = LibraryBudget()
    dense = dense_weight_flops(100_000_000)
    sparse = low_rank_message_flops(100, 64, 8)
    return {
        'status': 'illustrative arithmetic, not measured performance or equivalent capabilities',
        'symbol_bits_10000': symbol_bits(10_000),
        'packed_library_bytes': b.parts(),
        'packed_library_total_bytes': b.total(),
        'packed_library_decimal_MB': b.total() / 1e6,
        'dense_weight_FLOPs': dense,
        'low_rank_message_FLOPs': sparse,
        'arithmetic_ratio_not_speedup': dense / sparse,
        'example_kv_bytes_12L_512T_4KVH_64D_BF16': kv_bytes(12, 512, 4, 64, 2),
        'example_fast_weight_bytes_12L_8H_64D_BF16': fast_weight_bytes(12, 8, 64, 2),
        'break_even_example_calls': break_even_calls(1000, 10, 2),
        'omissions': ['metadata indexes and overhead', 'attention, activation, IO, retrieval, search, verification', 'hardware throughput and memory bandwidth', 'task accuracy']
    }


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))
