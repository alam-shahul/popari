"""Dataset-level similarity helpers."""

from __future__ import annotations

from collections.abc import Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from popari._sample_axis import SampleAxis


def compute_metagene_feature_correlations(
    dataset: ad.AnnData,
    feature_key: str,
    *,
    feature_column: str | None = None,
    embedding_key: str = "X",
    samples: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Correlate metagene activity with one observation feature within each
    sample.

    Args:
        dataset: Unified multisample AnnData.
        feature_key: Column in ``obs``, or a DataFrame key in ``obsm`` when
            ``feature_column`` is provided.
        feature_column: Column of the feature DataFrame in ``obsm``.
        embedding_key: Metagene activities in ``obsm``.
        samples: Samples to include, in the requested order; defaults to all.

    Returns:
        Pearson correlations with samples as rows and metagenes as columns
        (``m0``, ``m1``, ...). Constant or non-finite inputs follow SciPy's
        behavior and produce undefined correlations. The dataset is unchanged.

    """

    sample_axis = SampleAxis.from_anndata(dataset, sample_key=dataset.popari.sample_key)
    if samples is None:
        samples = sample_axis.names
    elif isinstance(samples, str):
        samples = (samples,)
    else:
        samples = tuple(samples)
    if not samples or len(set(samples)) != len(samples):
        raise ValueError("samples must select at least one sample without duplicates.")

    embeddings = np.asarray(dataset.obsm[embedding_key])
    if feature_column is None:
        feature = dataset.obs[feature_key].to_numpy(dtype=float)
    else:
        features = dataset.obsm[feature_key]
        if not isinstance(features, pd.DataFrame):
            raise TypeError("Selecting feature_column requires a DataFrame in obsm.")
        feature = features[feature_column].to_numpy(dtype=float)

    correlations = []
    for sample in samples:
        indices = sample_axis.indices(sample)
        if len(indices) < 2:
            raise ValueError(
                f"Sample {sample!r} must contain at least two observations.",
            )
        correlations.append(
            [pearsonr(metagene, feature[indices])[0] for metagene in embeddings[indices].T],
        )
    return pd.DataFrame(
        correlations,
        index=pd.Index(samples, name="sample"),
        columns=[f"m{index}" for index in range(embeddings.shape[1])],
    )


def calculate_dataset_similarity_matrix(
    dataset,
    similarity_function=pearsonr,
    feature_key: str = "X",
):
    """Compute a pairwise similarity matrix for sample-level average
    embeddings."""

    sample_axis = SampleAxis.from_anndata(
        dataset,
        sample_key=dataset.popari.sample_key,
    )
    embeddings = np.asarray(dataset.obsm[feature_key])
    feature_vectors = [embeddings[sample_axis.indices(sample)].mean(axis=0) for sample in sample_axis.names]
    num_samples = len(feature_vectors)
    similarity_matrix = np.zeros((num_samples, num_samples))
    for i, first in enumerate(feature_vectors):
        for j, second in enumerate(feature_vectors):
            similarity_matrix[i, j] = similarity_function(first, second)[0]
    return pd.DataFrame(
        similarity_matrix,
        index=sample_axis.names,
        columns=sample_axis.names,
    )


__all__ = [
    compute_metagene_feature_correlations.__name__,
    calculate_dataset_similarity_matrix.__name__,
]
