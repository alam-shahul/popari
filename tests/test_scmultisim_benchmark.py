import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array, eye

from popari.schema import SAMPLE_KEY_KEY, SCHEMA_VERSION, SCHEMA_VERSION_KEY
from scripts.scmultisim_benchmark import (
    build_method_input_from_case,
    evaluate_factorized_affinity_recovery,
    factorize_posthoc_affinities,
)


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
