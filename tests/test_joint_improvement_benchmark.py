from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy.sparse import csr_array

from scripts import run_joint_improvement_benchmark as benchmark


def test_discover_datasets_requires_complete_grid(tmp_path):
    with pytest.raises(ValueError, match="Expected 20"):
        benchmark.discover_datasets(tmp_path)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("popari", "model.regularization_groups={all:[progenitor_0"),
        ("nmf", "training.nmf_iterations=500"),
        ("spicemix-j", "model.groups=null"),
        ("spicemix-d", "model.groups=disjoint"),
        ("stamp", "--n-topics"),
        ("inspire", "model.n_spatial_factors=11"),
    ],
)
def test_build_command_uses_matched_k11_design(method, expected):
    command, _ = benchmark.build_command(
        method,
        Path("/data/dataset-a/processed_dataset.h5ad"),
        Path("/results"),
        Path("/repo"),
        Path("/inspire"),
    )

    assert any(argument in {"11", "model.K=11", "model.n_spatial_factors=11"} for argument in command)
    assert any(expected in argument for argument in command)
    assert "tracking.group=joint-improvement-rounded-k11" in command or "joint-improvement-rounded-k11" in command


def test_prepare_inspire_input_uses_normalized_counts_for_encoder(tmp_path):
    source = tmp_path / "source.h5ad"
    destination = tmp_path / "prepared.h5ad"
    dataset = ad.AnnData(X=csr_array([[9.0, 1.0], [2.0, 8.0]]))
    dataset.layers["counts"] = csr_array([[1, 3], [8, 2]], dtype=np.int64)
    dataset.obsm["ground_truth_X"] = np.array([[0.2, 0.8], [0.7, 0.3]])
    dataset.write_h5ad(source)

    benchmark.prepare_inspire_input(source, destination)
    prepared = ad.read_h5ad(destination)

    expected = np.log1p(np.array([[2_500.0, 7_500.0], [8_000.0, 2_000.0]]))
    np.testing.assert_allclose(prepared.X.toarray(), expected)
    np.testing.assert_array_equal(prepared.layers["counts"].toarray(), dataset.layers["counts"].toarray())
    np.testing.assert_array_equal(
        prepared.obsm["ground_truth_X"],
        dataset.obsm["ground_truth_X"],
    )
