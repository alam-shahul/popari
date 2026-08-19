from typing import NamedTuple

import numpy as np
import torch

from popari._graph import graph_neighbors


class IndependentSet:
    """Yield batches whose nodes are pairwise nonadjacent."""

    def __init__(self, adjacency, device, batch_size=50, indices=None, rng=None):
        self.N = adjacency.shape[0]
        self.adjacency = adjacency
        self.batch_size = batch_size
        self.indices = np.arange(self.N) if indices is None else np.asarray(indices, dtype=np.int64)
        self.indices_remaining = None
        self.device = device
        self.rng = np.random if rng is None else rng

    def __iter__(self):
        self.indices_remaining = set(self.indices)
        return self

    def __next__(self):
        if len(self.indices_remaining) == 0:
            raise StopIteration

        valid_indices = sample_graph_iid(
            self.adjacency,
            self.indices_remaining,
            self.batch_size,
            rng=self.rng,
        )
        self.indices_remaining -= set(valid_indices)
        return torch.tensor(valid_indices, device=self.device, dtype=torch.long)


def sample_graph_iid(adjacency, indices_remaining, sample_size, *, rng=None):
    rng = np.random if rng is None else rng
    valid_indices = []
    excluded_indices = set()
    effective_batch_size = min(sample_size, len(indices_remaining))
    candidate_indices = rng.choice(
        list(indices_remaining),
        size=effective_batch_size,
        replace=False,
    )
    for index in candidate_indices:
        if index not in excluded_indices:
            valid_indices.append(index)
            excluded_indices.update(graph_neighbors(adjacency, index))

    return valid_indices


class SpatialEmbeddingBatch(NamedTuple):
    """One globally independent update batch with sample placement metadata."""

    indices: torch.Tensor
    sample_ids: torch.Tensor
    positions: torch.Tensor
    max_sample_size: int


def _combine_spatial_embedding_batches(sample_batches):
    batches = []
    max_rounds = max(map(len, sample_batches), default=0)
    for round_index in range(max_rounds):
        chunks = []
        sample_ids = []
        positions = []
        max_sample_size = 0
        for sample_index, per_sample_batches in enumerate(sample_batches):
            if round_index >= len(per_sample_batches):
                continue
            chunk = per_sample_batches[round_index]
            chunks.append(chunk)
            sample_ids.append(torch.full_like(chunk, sample_index))
            positions.append(torch.arange(len(chunk), device=chunk.device))
            max_sample_size = max(max_sample_size, len(chunk))
        batches.append(
            SpatialEmbeddingBatch(
                indices=torch.cat(chunks),
                sample_ids=torch.cat(sample_ids),
                positions=torch.cat(positions),
                max_sample_size=max_sample_size,
            ),
        )
    return batches


def _sample_spatial_embedding_batches(level, sample, batch_size, rng):
    sample_indices_numpy = level.sample_axis.indices(sample)
    sample_adjacency = level.adjacency[sample_indices_numpy][:, sample_indices_numpy]
    sample_indices = level.sample_indices[sample]
    return [
        sample_indices.index_select(0, local_indices)
        for local_indices in IndependentSet(
            sample_adjacency,
            device=level.context["device"],
            batch_size=batch_size,
            rng=rng,
        )
    ]


def build_spatial_embedding_batches(level, batch_size=1024, *, rng=None):
    """Build one randomized independent-set partition across samples."""

    sample_batches = [
        _sample_spatial_embedding_batches(level, sample, batch_size, rng) for sample in level.sample_names
    ]
    return _combine_spatial_embedding_batches(sample_batches)
