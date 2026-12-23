import anndata as ad
import numpy as np
import pandas as pd
import pytest

from popari import pp
from popari._sample_axis import SampleAxis


@pytest.mark.parametrize("ordered", [None, False, True])
def test_compute_spatial_neighbors_builds_one_block_diagonal_graph(ordered):
    coordinates = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        ],
    )
    dataset = ad.AnnData(
        X=np.ones((8, 2)),
        obs=pd.DataFrame(
            {"sample": ["a", "b"] * 4},
            index=[f"cell_{index}" for index in range(8)],
        ),
    )
    dataset.var_names = ["gene_0", "gene_1"]
    dataset.obsm["spatial"] = coordinates
    if ordered is not None:
        dataset.obs["sample"] = pd.Categorical(
            dataset.obs["sample"],
            categories=["b", "a", "unused"],
            ordered=ordered,
        )

    result = pp.compute_spatial_neighbors(dataset, sample_key="sample")

    assert result is None
    assert isinstance(dataset.obs["sample"].dtype, pd.CategoricalDtype)
    axis = SampleAxis.from_anndata(dataset, sample_key="sample")
    assert axis.names == (("a", "b") if ordered is None else ("b", "a"))
    assert dataset.obs["sample"].cat.ordered == bool(ordered)
    source, target = dataset.obsp["adjacency_matrix"].nonzero()
    assert np.all(axis.codes[source] == axis.codes[target])
    assert dataset.obsp["adjacency_matrix"].nnz > 0
    assert "adjacency_list" not in dataset.obsm
