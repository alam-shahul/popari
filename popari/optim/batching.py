from typing import NamedTuple

import numpy as np
import torch

from popari._graph import graph_neighbors


def _independent_set_batches(adjacency, *, batch_size, device, rng):
    """Yield randomized batches whose nodes are pairwise nonadjacent."""

    remaining = set(range(adjacency.shape[0]))
    while remaining:
        candidates = rng.choice(
            list(remaining),
            size=min(batch_size, len(remaining)),
            replace=False,
        )
        selected = []
        excluded = set()
        for index in candidates:
            if index not in excluded:
                selected.append(index)
                excluded.update(graph_neighbors(adjacency, index))
        remaining.difference_update(selected)
        yield torch.tensor(selected, device=device, dtype=torch.long)


class SpatialEmbeddingBatch(NamedTuple):
    """One globally independent update batch with sample placement metadata."""

    indices: torch.Tensor
    sample_ids: torch.Tensor
    positions: torch.Tensor
    max_sample_size: int

    def select(self, rows):
        """Return selected rows while preserving their packed positions."""

        return SpatialEmbeddingBatch(
            self.indices[rows],
            self.sample_ids[rows],
            self.positions[rows],
            self.max_sample_size,
        )

    def matmul_by_sample(self, values, matrices):
        """Right-multiply each row by its sample-specific matrix."""

        packed = values.new_zeros((len(matrices), self.max_sample_size, values.shape[1]))
        packed[self.sample_ids, self.positions] = values
        transformed = torch.bmm(packed, matrices)
        return transformed[self.sample_ids, self.positions]


def build_spatial_embedding_batches(level, batch_size=1024, *, rng=None):
    """Build one randomized independent-set partition across samples."""

    rng = np.random if rng is None else rng
    sample_batches = []
    for sample in level.sample_names:
        sample_rows = level.sample_axis.indices(sample)
        sample_adjacency = level.adjacency[sample_rows][:, sample_rows]
        sample_indices = level.sample_indices[sample]
        sample_batches.append(
            [
                sample_indices.index_select(0, local_indices)
                for local_indices in _independent_set_batches(
                    sample_adjacency,
                    batch_size=batch_size,
                    device=level.context["device"],
                    rng=rng,
                )
            ],
        )

    combined_batches = []
    for round_index in range(max(map(len, sample_batches), default=0)):
        chunks = [batches[round_index] for batches in sample_batches if round_index < len(batches)]
        sample_ids = [
            torch.full_like(batches[round_index], sample_index)
            for sample_index, batches in enumerate(sample_batches)
            if round_index < len(batches)
        ]
        positions = [torch.arange(len(chunk), device=chunk.device) for chunk in chunks]
        combined_batches.append(
            SpatialEmbeddingBatch(
                indices=torch.cat(chunks),
                sample_ids=torch.cat(sample_ids),
                positions=torch.cat(positions),
                max_sample_size=max(map(len, chunks)),
            ),
        )
    return combined_batches
