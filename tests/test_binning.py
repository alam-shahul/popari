import numpy as np
import pytest

from popari._binning_utils import GridDownsampler, PartitionDownsampler
from popari.io import load_anndata, save_anndata_hierarchy
from popari.model import load_trained_model
from tests._training import train_model


@pytest.mark.parametrize("operation", ["construct", "reload", "reload_expression"])
def test_hierarchy_preserves_sample_order_with_unequal_samples(
    adata_factory,
    hierarchical_model_factory,
    tmp_path,
    operation,
):
    adata = adata_factory(num_cells=64, replicate_names=["z", "a"])
    adata = adata[:100].copy()
    model = hierarchical_model_factory(adata=adata)
    if operation != "construct":
        path = tmp_path / "hierarchy"
        save_anndata_hierarchy(path, model.materialize_results(), ignore_raw_data=operation == "reload_expression")
        model = load_trained_model(path)
        if operation == "reload_expression":
            model._reload_expression(adata)
    fine, coarse = model.hierarchy

    assert fine.sample_names == coarse.sample_names == ("z", "a")
    assert len(coarse.sample_axis.indices("z")) != len(coarse.sample_axis.indices("a"))
    for index, sample in enumerate(coarse.sample_names):
        assignments = coarse.adata.obsm["bin_assignments"][coarse.sample_axis.indices(sample)]
        assignments = assignments[:, fine.sample_axis.indices(sample)]
        expected = assignments @ fine.Ys[index].to_dense().numpy()
        np.testing.assert_allclose(coarse.Ys[index].to_dense().numpy(), expected)


@pytest.mark.baseline
def test_grid_binning_produces_valid_assignments(adata_factory):
    dataset = adata_factory(num_cells=64, num_replicates=1)
    downsampler = GridDownsampler()
    key = "bin_assignments"
    binned_dataset, _ = downsampler.downsample(
        dataset,
        bin_assignments_key=key,
        chunks=2,
        downsample_rate=0.5,
    )

    assignments = binned_dataset.obsm[key].toarray()
    assert len(binned_dataset) < len(dataset)
    assert assignments.shape[1] == len(dataset)
    assert np.all(assignments.sum(axis=0) == 1)


@pytest.mark.baseline
def test_partition_binning_produces_valid_assignments(adata_factory):
    dataset = adata_factory(num_cells=64, num_replicates=1)
    downsampler = PartitionDownsampler()
    key = "bin_assignments"
    binned_dataset, _ = downsampler.downsample(
        dataset,
        bin_assignments_key=key,
        downsample_rate=0.5,
    )

    assignments = binned_dataset.obsm[key].toarray()
    assert len(binned_dataset) < len(dataset)
    assert assignments.shape[1] == len(dataset)
    assert np.all(assignments.sum(axis=0) == 1)


@pytest.mark.gpu
@pytest.mark.expensive
def test_hierarchical_superresolution_is_finite(hierarchical_model_factory, gpu_context):
    model = hierarchical_model_factory(
        hierarchical_levels=2,
        torch_context=gpu_context,
        initial_context=gpu_context,
    )
    trainer = train_model(model)
    trainer.superresolve(n_epochs=2, tol=1e-6, use_manual_gradients=False)

    for level in range(model.hierarchical_levels):
        assert np.isfinite(model.nll(level=level)).all()


@pytest.mark.expensive
def test_hierarchical_save_load_and_reload_expression(hierarchical_model_factory, tmp_path):
    model = hierarchical_model_factory(hierarchical_levels=2)
    raw_adata = model.adata.copy()

    trainable_path = tmp_path / "superresolved_results"
    untrainable_path = tmp_path / "untrainable_results"

    hierarchy = model.materialize_results()
    save_anndata_hierarchy(trainable_path, hierarchy)
    save_anndata_hierarchy(untrainable_path, hierarchy, ignore_raw_data=True)

    reloaded_trainable = load_trained_model(trainable_path)
    reloaded_untrainable = load_trained_model(untrainable_path)
    reloaded_untrainable._reload_expression(raw_adata)

    for level in range(model.hierarchical_levels):
        assert model.hierarchy[level].adata.shape == reloaded_trainable.hierarchy[level].adata.shape

    assert reloaded_untrainable.adata.X.sum() > 0


@pytest.mark.expensive
def test_load_anndata_roundtrip_for_saved_hierarchy(hierarchical_model_factory, tmp_path):
    model = hierarchical_model_factory(hierarchical_levels=2)
    filepath = tmp_path / "hierarchy_results"
    save_anndata_hierarchy(filepath, model.materialize_results())

    reloaded = load_anndata(filepath / "level_0.h5ad")

    assert reloaded.shape == model.hierarchy[0].adata.shape
    assert reloaded.popari.sample_names == tuple(model.replicate_names)
