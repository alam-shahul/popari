import anndata as ad
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy.sparse import csr_array, eye

from popari.benchmark import prepare_scmultisim_datasets
from popari.schema import SAMPLE_KEY_KEY, SCHEMA_VERSION, SCHEMA_VERSION_KEY
from scripts.generate_runtime_benchmark import compose_runtime_case, resolve_runtime_task, runtime_specs
from scripts.generate_scmultisim_diffusion import compose_diffusion_case, resolve_diffusion_task
from scripts.generate_scmultisim_spatial_mixing import compose_spatial_mixing_case, resolve_spatial_mixing_task
from scripts.scmultisim_benchmark import (
    benchmark_replicate_names,
    build_method_input_from_case,
    evaluate_factorized_affinity_recovery,
    factorize_posthoc_affinities,
)


def diffusion_generation_config(tmp_path, **overrides):
    values = {
        "benchmark_root": str(tmp_path),
        "collection_name": "spatial_diffusion_no_cci_phyla5_multisample",
        "cohorts": list(range(20)),
        "diffusion_times": [0.0, 1.0, 2.0, 4.0],
        "replicates_per_time": 3,
        "num_genes": 200,
        "num_cells": 500,
        "num_cifs": 50,
        "cif_sigma": 0.1,
        "diff_cif_fraction": 0.9,
        "vary": "s",
        "intrinsic_noise": 1.0,
        "discrete_min_pop_size": 20,
        "discrete_pop_size": [100] * 5,
        "overwrite": False,
    }
    values.update(overrides)
    return OmegaConf.create(values)


def runtime_generation_config(tmp_path):
    return OmegaConf.create(
        {
            "task_index": None,
            "data_root": str(tmp_path / "runtime_scaling"),
            "generation": {
                "cohort": 0,
                "cells_per_sample_values": [250, 500, 1000, 2000, 4000, 8000],
                "replicates_per_time_values": [1, 2, 4, 8, 16, 32],
                "fixed_replicates_per_time": 3,
                "fixed_cells_per_sample": 500,
                "reference_cells_per_sample": 500,
                "reference_grid_size": 35,
                "diffusion_times": [0.0, 1.0, 2.0, 4.0],
                "num_cell_types": 5,
                "num_genes": 200,
                "num_cifs": 50,
                "cif_sigma": 0.1,
                "diff_cif_fraction": 0.9,
                "vary": "s",
                "intrinsic_noise": 1.0,
                "discrete_min_pop_size": 20,
            },
            "overwrite": False,
        },
    )


def test_runtime_generation_grid_spans_cells_and_samples(tmp_path):
    config = runtime_generation_config(tmp_path)
    specs = runtime_specs(config)

    assert len(specs) == 12
    assert len({spec["dataset_id"] for spec in specs}) == 12
    assert resolve_runtime_task(config, 0)["num_cells"] == 250
    assert resolve_runtime_task(config, 5)["num_cells"] == 8000
    assert resolve_runtime_task(config, 6)["scale"] == 4
    assert resolve_runtime_task(config, 11)["scale"] == 128

    large_slide = compose_runtime_case(config, specs[5])
    assert large_slide.experiment.options.cci["grid.size"] == 140

    composed = compose_runtime_case(config, specs[-1])
    assert composed.benchmark_root == str(tmp_path)
    assert composed.experiment.name == "runtime_scaling"
    assert composed.benchmark_variant == "num_samples_128_cohort_0"
    assert composed.experiment.options.num_cells == 500
    assert composed.experiment.options.cci["grid.size"] == 35
    assert list(composed.experiment.options.discrete_pop_size) == [100] * 5
    assert composed.experiment.spatial_diffusion.replicates_per_time == 32


def test_diffusion_generation_composes_balanced_replicated_cohort(tmp_path):
    config = diffusion_generation_config(tmp_path)

    assert resolve_diffusion_task(config, 0) == 0
    assert resolve_diffusion_task(config, 19) == 19
    with pytest.raises(ValueError, match="between 0 and 19"):
        resolve_diffusion_task(config, 20)

    composed = compose_diffusion_case(config, cohort=7)
    assert composed.experiment.options.num_cells == 500
    assert composed.experiment.options.num_genes == 200
    assert composed.experiment.options.num_cifs == 50
    assert composed.experiment.options.cif_sigma == 0.1
    assert composed.experiment.options.diff_cif_fraction == 0.9
    assert composed.experiment.options.vary == "s"
    assert composed.experiment.options.intrinsic_noise == 1.0
    assert composed.experiment.options.discrete_min_pop_size == 20
    assert list(composed.experiment.options.discrete_pop_size) == [100] * 5
    assert composed.experiment.options.cci["start.layer"] == 500
    assert list(composed.experiment.spatial_diffusion.times) == [0.0, 1.0, 2.0, 4.0]
    assert composed.experiment.spatial_diffusion.replicates_per_time == 3
    assert composed.experiment.spatial_diffusion.cohort == 7
    assert benchmark_replicate_names(composed) == tuple(
        f"diffusion_{time}_rep{replicate}" for time in range(4) for replicate in range(1, 4)
    )


def test_diffusion_generation_composes_balanced_n250_pilot(tmp_path):
    config = diffusion_generation_config(
        tmp_path,
        collection_name="spatial_diffusion_no_cci_phyla5_multisample_n250_pilot",
        cohorts=[0],
        num_cells=250,
        discrete_pop_size=[50] * 5,
    )

    composed = compose_diffusion_case(config, cohort=0)

    assert composed.experiment.name == "spatial_diffusion_no_cci_phyla5_multisample_n250_pilot"
    assert composed.experiment.options.num_cells == 250
    assert list(composed.experiment.options.discrete_pop_size) == [50] * 5
    assert composed.experiment.options.cci["start.layer"] == 250
    assert benchmark_replicate_names(composed) == tuple(
        f"diffusion_{time}_rep{replicate}" for time in range(4) for replicate in range(1, 4)
    )


def test_diffusion_generation_rejects_population_size_mismatch(tmp_path):
    config = diffusion_generation_config(tmp_path, discrete_pop_size=[100, 100, 100, 100, 99])

    with pytest.raises(ValueError, match="discrete_pop_size must sum to num_cells"):
        compose_diffusion_case(config, cohort=0)


def test_spatial_mixing_generation_grid_pairs_cohorts_across_fractions(tmp_path):
    config = OmegaConf.create(
        {
            "benchmark_root": str(tmp_path),
            "collection_name": "spatial_mixing_test",
            "diff_cif_fractions": [0.1, 0.2],
            "cohorts": [0, 1, 2],
            "num_cells": 500,
            "num_cifs": 50,
            "cif_sigma": 0.1,
            "vary": "s",
            "intrinsic_noise": 1.0,
            "discrete_pop_size": [100, 100, 100, 100, 100],
            "overwrite": False,
        },
    )

    assert resolve_spatial_mixing_task(config, 0) == (0.1, 0)
    assert resolve_spatial_mixing_task(config, 3) == (0.2, 0)
    assert resolve_spatial_mixing_task(config, 5) == (0.2, 2)
    with pytest.raises(ValueError, match="between 0 and 5"):
        resolve_spatial_mixing_task(config, 6)

    low = compose_spatial_mixing_case(config, 0.1, 2)
    high = compose_spatial_mixing_case(config, 0.2, 2)
    assert low.experiment.options.diff_cif_fraction == 0.1
    assert high.experiment.options.diff_cif_fraction == 0.2
    assert list(low.experiment.options.discrete_pop_size) == [100] * 5
    assert low.experiment.options.num_cells == 500
    assert low.experiment.options.num_cifs == 50
    assert low.experiment.options.cif_sigma == 0.1
    assert low.experiment.options.vary == "s"
    assert low.experiment.options.intrinsic_noise == 1.0
    assert all(replicate.options.cci["start.layer"] == 500 for replicate in low.experiment.replicates)
    assert low.experiment.replicates[0].options.rand_seed == high.experiment.replicates[0].options.rand_seed
    assert low.experiment.replicates[1].options.rand_seed == high.experiment.replicates[1].options.rand_seed
    assert low.experiment.replicates[0].options.rand_seed != low.experiment.replicates[1].options.rand_seed
    assert low.benchmark_variant == "diff_cif_fraction_0_1_cohort_2"


def test_spatial_mixing_generation_rejects_population_size_mismatch(tmp_path):
    config = OmegaConf.create(
        {
            "benchmark_root": str(tmp_path),
            "collection_name": "spatial_mixing_test",
            "num_cells": 500,
            "num_cifs": 50,
            "cif_sigma": 0.1,
            "vary": "s",
            "intrinsic_noise": 1.0,
            "discrete_pop_size": [100, 100, 100, 100, 99],
            "overwrite": False,
        },
    )

    with pytest.raises(ValueError, match="discrete_pop_size must sum to num_cells"):
        compose_spatial_mixing_case(config, 0.9, 0)


def test_prepare_scmultisim_datasets_builds_one_canonical_multisample_artifact():
    raw_datasets = []
    for sample, time in (("early", 0.0), ("late", 1.0)):
        dataset = ad.AnnData(
            csr_array(np.array([[2, 0], [0, 3], [1, 1], [4, 0]], dtype=int)),
            obs=pd.DataFrame(
                {"cell_type": ["a", "b", "a", "b"]},
                index=[f"{sample}_{index}" for index in range(4)],
            ),
        )
        dataset.obsm["spatial"] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
        dataset.uns["sample"] = {"name": sample}
        dataset.uns["cci"] = {"spatial_diffusion": {"time": time}}
        raw_datasets.append(dataset)

    combined = prepare_scmultisim_datasets(raw_datasets, categories=("a", "b"))

    assert combined.popari.sample_names == ("early", "late")
    assert combined.obs["cell_type"].cat.categories.tolist() == ["a", "b"]
    assert combined.obs.groupby("batch", observed=True)["diffusion_time"].first().tolist() == [0.0, 1.0]
    assert np.issubdtype(combined.layers["counts"].dtype, np.integer)
    assert combined.X.max() > 1
    np.testing.assert_array_equal(combined.obsm["ground_truth_X"].sum(axis=1), 1)
    assert combined.obsp["adjacency_matrix"].shape == (8, 8)
    assert "ground_truth_M" not in combined.uns


def test_prepare_scmultisim_datasets_requires_every_cell_type_per_sample():
    dataset = ad.AnnData(
        csr_array(np.ones((3, 2), dtype=int)),
        obs=pd.DataFrame({"cell_type": ["a", "a", "a"]}),
    )
    dataset.obsm["spatial"] = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    dataset.uns["sample"] = {"name": "sample"}

    with pytest.raises(ValueError, match="missing scMultiSim cell types"):
        prepare_scmultisim_datasets([dataset], categories=("a", "b"))


def test_build_method_input_from_case_discovers_raw_replicates(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for sample in ("sample_a", "sample_b"):
        dataset = ad.AnnData(
            csr_array(np.array([[1, 0], [0, 1], [1, 1]], dtype=float)),
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(["a", "b", "a"])},
                index=[f"{sample}_{index}" for index in range(3)],
            ),
        )
        dataset.obsm["spatial"] = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
        dataset.uns["sample"] = {"name": sample}
        dataset.write_h5ad(raw_dir / f"{sample}.h5ad")

    combined = build_method_input_from_case(tmp_path, kind="popari")

    assert combined.popari.sample_names == ("sample_a", "sample_b")
    assert combined.n_obs == 6


def test_factorized_affinity_recovery_aligns_metagenes_and_spatial_factors():
    samples = ("early", "late")
    categories = ("a", "b", "c")
    factor_for_category = np.array([2, 0, 1])
    true_A = np.array([[0.8, 0.2, 0.0], [0.0, 0.3, 0.7]])
    true_B = {
        "early": np.array([[-2.0, 0.4], [0.4, 1.0]]),
        "late": np.array([[-1.0, -0.2], [-0.2, 2.0]]),
    }
    learned_row_order = np.array([1, 0])

    obs = pd.DataFrame(
        {
            "batch": pd.Categorical(np.repeat(samples, len(categories)), categories=samples, ordered=True),
            "cell_type": list(categories) * len(samples),
        },
        index=[f"cell_{index}" for index in range(len(samples) * len(categories))],
    )
    embeddings = np.zeros((len(obs), len(categories)))
    for index, category_index in enumerate(np.tile(np.arange(len(categories)), len(samples))):
        embeddings[index, factor_for_category[category_index]] = 1
    learned_A = np.zeros_like(true_A)
    learned_A[:, factor_for_category] = true_A
    learned_A = learned_A[learned_row_order]
    learned_B = {}
    sigma = {}
    for sample in samples:
        learned_B[sample] = true_B[sample][np.ix_(learned_row_order, learned_row_order)]
        sigma[sample] = learned_A.T @ learned_B[sample] @ learned_A

    adata = ad.AnnData(np.zeros((len(obs), 1)), obs=obs)
    adata.obsm["X"] = embeddings
    adata.obsp["adjacency_matrix"] = csr_array(eye(len(obs), format="csr"))
    adata.uns[SAMPLE_KEY_KEY] = "batch"
    adata.uns[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    adata.uns["spatial_affinity_factors"] = {
        "A": learned_A,
        "B": learned_B,
    }
    adata.uns["Sigma_x_inv"] = sigma

    recovery = evaluate_factorized_affinity_recovery(
        adata,
        true_A,
        true_B,
        {"early": 0.0, "late": 1.0},
        categories=categories,
    )

    np.testing.assert_allclose(recovery["aligned_A"], true_A)
    for sample in samples:
        np.testing.assert_allclose(recovery["aligned_B"][sample], true_B[sample])
    assert recovery["summary"]["a_mean_row_cosine"] == 1
    assert recovery["summary"]["a_rmse"] == 0
    assert recovery["summary"]["b_slope_cosine"] == 1
    assert recovery["summary"]["b_scale_aligned_nrmse"] == 0
    assert recovery["summary"]["sigma_slope_cosine"] == pytest.approx(1)
    assert recovery["summary"]["sigma_slope_scale_aligned_nrmse"] == pytest.approx(0, abs=1e-12)
    assert recovery["summary"]["sigma_slope_off_diagonal_cosine"] == pytest.approx(1)
    assert recovery["summary"]["sigma_slope_off_diagonal_scale_aligned_nrmse"] == pytest.approx(0, abs=1e-12)


def test_factorize_posthoc_affinities_reconstructs_sample_matrices():
    samples = ("early", "late")
    transform = np.array([[0.8, 0.2, 0.0], [0.0, 0.3, 0.7]])
    interactions = {
        "early": np.array([[-2.0, 0.4], [0.4, 1.0]]),
        "late": np.array([[-1.0, -0.2], [-0.2, 2.0]]),
    }
    obs = pd.DataFrame(
        {"batch": pd.Categorical(samples, categories=samples, ordered=True)},
        index=samples,
    )
    adata = ad.AnnData(np.zeros((len(samples), 1)), obs=obs)
    adata.obsp["adjacency_matrix"] = csr_array(eye(len(obs), format="csr"))
    adata.uns[SAMPLE_KEY_KEY] = "batch"
    adata.uns[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    adata.uns["posthoc"] = {sample: transform.T @ interactions[sample] @ transform for sample in samples}

    factors = factorize_posthoc_affinities(
        adata,
        "posthoc",
        rank=2,
        output_key="posthoc_factors",
        n_epochs=4_000,
    )

    assert factors is adata.uns["posthoc_factors"]
    np.testing.assert_allclose(factors["A"].sum(axis=1), 1)
    for sample in samples:
        reconstructed = factors["A"].T @ factors["B"][sample] @ factors["A"]
        np.testing.assert_allclose(reconstructed, adata.uns["posthoc"][sample], atol=2e-2)
        np.testing.assert_allclose(factors["B"][sample], factors["B"][sample].T)
