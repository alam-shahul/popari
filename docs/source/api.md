```{eval-rst}
.. toctree::
    :maxdepth: 1
    :hidden:
    :titlesonly:

```

# API

## Model and training

Core entry points for constructing and training Popari models.

```{eval-rst}
.. currentmodule:: popari

.. autosummary::
    :toctree: api/
    :recursive:

    Popari
    Trainer
    from_pretrained
```

## Input and output: `io`

Read and write canonical unified Popari results.

```{eval-rst}
.. currentmodule:: popari.io

.. autosummary::
    :toctree: api/
    :recursive:

    load_anndata
    save_anndata
    load_anndata_hierarchy
    save_anndata_hierarchy
```

## Preprocessing: `pp`

Prepare unified expression data, annotations, sample subsets, and spatial
graphs.

```{eval-rst}
.. currentmodule:: popari.pp

.. autosummary::
    :toctree: api/
    :recursive:

    pca
    compute_spatial_neighbors
    remove_connectivity_artifacts
    relabel_categories
    subset_samples
```

## Analysis: `tl`

Postprocess embeddings and quantify clusters, metagenes, spatial interactions,
sample differences, and trajectories.

```{eval-rst}
.. currentmodule:: popari.tl

.. autosummary::
    :toctree: api/
    :recursive:

    postprocess_embeddings
    compute_metagene_proportions
    metagene_enrichment_permutation
    cluster
    cluster_domains
    leiden
    umap
    compute_ari_scores
    compute_silhouette_scores
    compute_confusion_matrix
    evaluate_classification_task
    compute_empirical_correlations
    compute_columnwise_autocorrelation
    propagate_labels
    call_de_genes
    compile_de_genes
    compute_category_marker_scores
    compute_metagene_signature_expression
    compute_gene_set_auroc
    compute_gene_set_enrichment
    compute_metagene_enrichment
    compute_edge_interactions
    compute_differential_edge_interactions
    compute_posthoc_colocalization
    match_categories_to_factors
    aggregate_sample_matrices
    calculate_dataset_similarity_matrix
    compute_metagene_feature_correlations
    matrix_trends
    normalized_affinity_trends
```

## Plotting: `pl`

Visualize embeddings, spatial annotations, metagenes, affinities, interactions,
gene sets, and sample trajectories.

```{eval-rst}
.. currentmodule:: popari.pl

.. autosummary::
    :toctree: api/
    :recursive:

    set_notebook_mode
    in_situ
    umap
    all_embeddings
    metagene_embedding
    embedding_label_dotplot
    embedding_label_heatmap
    spatial_affinity_heatmap
    spatial_affinity_factor_heatmap
    matrix_heatmap
    matrix_heatmap_panel
    sample_to_sample_matrix_distance_heatmap
    multireplicate_heatmap
    multigroup_heatmap
    confusion_matrix
    category_marker_heatmap
    edge_interactions
    edge_interactions_panel
    cell_category_interaction_scatter
    affinity_difference
    metagene_proportion_difference
    metagene_correlations
    enrichment_barplot
    enrichment_dotplot
    gene_set_auroc_heatmap
    gene_set_upset
    metagene_signature_heatmap
    matrix_trend_dotplot
    metagene_enrichment_trends
    normalized_affinity_trends
```

Compare metagene activities with an observation feature using
`tl.compute_metagene_feature_correlations`. It returns a sample-by-metagene
DataFrame; `pl.metagene_correlations` shows individual samples and their mean:

```python
correlations = tl.compute_metagene_feature_correlations(
    adata, "image_summary_features", feature_column="summary_ch-0_mean"
)
fig = pl.metagene_correlations(correlations, title="Protein correspondence")
```

Set `sample_size=36` and `mean_size=64` for larger sample dots and mean diamonds.
Both sizes are marker areas in points squared.

Affinity heatmaps support a rotated triangular layout through the shared
matrix renderer. The standard layout remains the default:

```python
pl.spatial_affinity_heatmap(adata, mode="rotated")
pl.affinity_difference(adata, comparison, reference, mode="rotated")
```

The rotated layout shows the lower triangle, with the diagonal across the top,
and preserves metagene indexing and color scaling. It can also be requested directly
with `pl.matrix_heatmap(matrix, mode="rotated")`.

Use `skew=25` for a flatter triangle, for example
`pl.affinity_difference(adata, comparison, reference, mode="rotated", skew=25)`.
The default is `skew=15`; larger values flatten the triangle while keeping its
diagonal horizontal. Values must lie strictly between -45 and 45 degrees.
This option is ignored in the standard layout.

## Simulation

Generate and evaluate synthetic multisample spatial transcriptomics data.

```{eval-rst}
.. currentmodule:: popari

.. autosummary::
    :toctree: api/
    :recursive:

    simulation
```
