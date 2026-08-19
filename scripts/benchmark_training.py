#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def _grid_coordinates(num_cells: int) -> np.ndarray:
    width = int(np.ceil(np.sqrt(num_cells)))
    xs, ys = np.meshgrid(np.arange(width), np.arange(width))
    return np.column_stack([xs.ravel(), ys.ravel()])[:num_cells].astype(float)


def _make_dataset(rng, replicate_name: str, num_cells: int, num_genes: int, latent_dim: int, offset: float):
    import anndata as ad
    from scipy.sparse import csr_array

    from popari import pp

    metagenes = rng.gamma(shape=2.0, scale=1.0, size=(latent_dim, num_genes))
    assignments = np.arange(num_cells) % latent_dim
    weights = np.full((num_cells, latent_dim), 0.05)
    weights[np.arange(num_cells), assignments] = 1.0 + offset
    expression = weights @ metagenes + 0.05 * rng.random((num_cells, num_genes))

    dataset = ad.AnnData(X=csr_array(expression))
    dataset.obs["batch"] = replicate_name
    dataset.obs["cell_type"] = np.array([f"type_{index}" for index in assignments], dtype=object)
    dataset.obs["domain"] = np.where(assignments % 2 == 0, "left", "right")
    dataset.obsm["spatial"] = _grid_coordinates(num_cells)
    dataset.var_names = [f"gene_{index}" for index in range(num_genes)]
    pp.compute_spatial_neighbors(dataset)
    return dataset


def _run_single(
    repo_root: Path,
    device: str,
    repeats: int,
    warmup: int,
    rounds: int,
    component: str,
    num_samples: int,
    cells_per_sample: int,
    num_genes: int,
    latent_dim: int,
    spatial_affinity_epochs: int,
    nmf_variant: str,
    embedding_mini_iterations: int,
    report_nll: bool,
    random_state: int,
):
    import torch

    sys.path.insert(0, str(repo_root))
    from popari.model import Popari
    from popari.optim.embedding import estimate_weight_wonbr, estimate_weights_nonspatial
    from popari.train import Trainer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")

    previous_threads = torch.get_num_threads()
    if device == "cpu":
        torch.set_num_threads(1)

    try:

        def build_model():
            import anndata as ad
            import pandas as pd

            rng = np.random.default_rng(random_state)
            datasets = [
                _make_dataset(
                    rng,
                    str(sample),
                    cells_per_sample,
                    num_genes,
                    latent_dim,
                    sample / max(num_samples - 1, 1) * 0.1,
                )
                for sample in range(num_samples)
            ]
            adata = ad.concat(datasets, index_unique="-", pairwise=True)
            adata.obs["batch"] = pd.Categorical(
                adata.obs["batch"].astype(str),
                categories=[str(sample) for sample in range(num_samples)],
                ordered=True,
            )
            context = {"device": device, "dtype": torch.float64}
            return Popari(
                K=latent_dim,
                adata=adata,
                lambda_Sigma_x_inv=1e-3,
                groups="disjoint",
                regularization_groups={"all": [str(sample) for sample in range(num_samples)]},
                initialization_method="svd",
                torch_context=context,
                initial_context=context,
                random_state=random_state,
                verbose=0,
                embedding_mini_iterations=embedding_mini_iterations,
            )

        def update_nmf_embeddings(trainer):
            level = trainer.training_level
            if nmf_variant == "sequential":
                losses = []
                for sample_index, sample in enumerate(level.sample_names):
                    indices = level.sample_indices[sample]
                    loss, embedding = estimate_weight_wonbr(
                        level,
                        level.Ys[sample_index].to(level.context["device"]),
                        level.metagenes,
                        level.embeddings[indices],
                        level.sigma_yxs[sample_index],
                        level.prior_x_modes[sample_index],
                        level.prior_xs[sample_index],
                        n_epochs=embedding_mini_iterations,
                    )
                    level.embeddings.index_copy_(0, indices, embedding)
                    losses.append(loss)
                return float(np.mean(losses))

            check_frequency = int(nmf_variant.rsplit("-", 1)[1])
            loss, embeddings = estimate_weights_nonspatial(
                level,
                level.metagenes,
                n_epochs=embedding_mini_iterations,
                check_frequency=check_frequency,
            )
            level.embeddings.copy_(embeddings)
            return loss

        def measure_once():
            model = build_model()
            trainer = Trainer(
                model,
                nmf_iterations=0,
                iterations=rounds if component == "training" else 0,
                spatial_affinity_epochs=spatial_affinity_epochs,
                verbose=0,
            )
            optimizer = None
            if component == "affinity":
                if hasattr(trainer, "_create_spatial_affinity_optimizer"):
                    optimizer = trainer._create_spatial_affinity_optimizer(trainer.training_level)
                else:
                    optimizer = trainer._create_spatial_affinity_optimizers(trainer.training_level)

            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
            else:
                start = time.process_time()

            if component == "affinity":
                for _ in range(rounds):
                    trainer._update_spatial_affinities(
                        trainer.training_level,
                        optimizer,
                        differentiate=True,
                        n_epochs=spatial_affinity_epochs,
                    )
            elif component == "training":
                trainer.train()
            elif component == "nmf-embedding":
                trainer.training_level._recompute_observation_noise()
                update_nmf_embeddings(trainer)
            elif component == "spatial-embedding":
                trainer.training_level._recompute_observation_noise()
                for _ in range(rounds):
                    trainer._update_embeddings(use_neighbors=True)
            elif component == "spatial-step":
                for _ in range(rounds):
                    trainer._update_parameters(update_spatial_affinities=False)
                    trainer._update_embeddings(use_neighbors=True)
            else:
                for _ in range(rounds):
                    trainer._update_parameters(update_spatial_affinities=False)
                    update_nmf_embeddings(trainer)
                    if report_nll:
                        trainer.model.nll(level=trainer.model.hierarchical_levels - 1, use_spatial=False)

            if device == "cuda":
                torch.cuda.synchronize()
                end = time.perf_counter()
                peak_memory_bytes = torch.cuda.max_memory_allocated()
            else:
                end = time.process_time()
                peak_memory_bytes = 0
            nll = np.asarray(
                trainer.model.nll(
                    level=trainer.model.hierarchical_levels - 1,
                    use_spatial=component in {"affinity", "training", "spatial-embedding", "spatial-step"},
                ),
            ).item()
            return end - start, peak_memory_bytes, nll

        for _ in range(warmup):
            measure_once()

        measurements = [measure_once() for _ in range(repeats)]
    finally:
        if device == "cpu":
            torch.set_num_threads(previous_threads)

    timings = [timing for timing, _, _ in measurements]
    peak_memory = [memory for _, memory, _ in measurements]
    nlls = [nll for _, _, nll in measurements]
    result = {
        "repo_root": str(repo_root),
        "device": device,
        "repeats": repeats,
        "warmup": warmup,
        "rounds": rounds,
        "component": component,
        "num_samples": num_samples,
        "cells_per_sample": cells_per_sample,
        "num_genes": num_genes,
        "K": latent_dim,
        "spatial_affinity_epochs": spatial_affinity_epochs,
        "nmf_variant": nmf_variant,
        "embedding_mini_iterations": embedding_mini_iterations,
        "report_nll": report_nll,
        "random_state": random_state,
        "timings": timings,
        "median_seconds": float(np.median(timings)),
        "mean_seconds": float(np.mean(timings)),
        "min_seconds": float(np.min(timings)),
        "max_seconds": float(np.max(timings)),
        "observations_per_second": float(num_samples * cells_per_sample * rounds / np.median(timings)),
        "peak_memory_bytes": peak_memory,
        "max_peak_memory_bytes": int(max(peak_memory, default=0)),
        "nlls": nlls,
        "median_nll": float(np.median(nlls)),
    }
    print(json.dumps(result))


def _run_subprocess(script_path: Path, repo_root: Path, args):
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--single-run",
            "--repo-root",
            str(repo_root),
            "--device",
            args.device,
            "--repeats",
            str(args.repeats),
            "--warmup",
            str(args.warmup),
            "--rounds",
            str(args.rounds),
            "--component",
            args.component,
            "--num-samples",
            str(args.num_samples),
            "--cells-per-sample",
            str(args.cells_per_sample),
            "--num-genes",
            str(args.num_genes),
            "--K",
            str(args.K),
            "--spatial-affinity-epochs",
            str(args.spatial_affinity_epochs),
            "--nmf-variant",
            args.nmf_variant,
            "--embedding-mini-iterations",
            str(args.embedding_mini_iterations),
            *(["--report-nll"] if args.report_nll else []),
            "--random-state",
            str(args.random_state),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Benchmark subprocess failed for {repo_root}:\n{completed.stderr.rstrip()}",
        )
    stdout_lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return json.loads(stdout_lines[-1])


def _export_git_ref(repo_root: Path, git_ref: str, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "archive", git_ref],
        check=True,
        cwd=repo_root,
        capture_output=True,
    )
    extract = subprocess.run(
        ["tar", "-x", "-C", str(destination)],
        input=archive.stdout,
        check=True,
    )
    return extract


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Popari training on the current tree and an optional git ref.",
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--baseline-ref", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--component",
        choices=[
            "affinity",
            "training",
            "nmf-embedding",
            "nmf-step",
            "nmf-training",
            "spatial-embedding",
            "spatial-step",
        ],
        default="affinity",
    )
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--cells-per-sample", type=int, default=500)
    parser.add_argument("--num-genes", type=int, default=50)
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--spatial-affinity-epochs", type=int, default=200)
    parser.add_argument(
        "--nmf-variant",
        choices=["all", "sequential", "batched-1", "batched-5", "batched-10", "batched-25"],
        default="batched-10",
    )
    parser.add_argument("--embedding-mini-iterations", type=int, default=100)
    parser.add_argument("--report-nll", action="store_true")
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--single-run", action="store_true")
    args = parser.parse_args()

    if args.nmf_variant == "all":
        if args.single_run or not args.component.startswith("nmf-"):
            raise ValueError("--nmf-variant=all requires a non-single NMF component benchmark.")
        variants = ["sequential", "batched-1", "batched-5", "batched-10", "batched-25"]
        results = {}
        for variant in variants:
            args.nmf_variant = variant
            results[variant] = _run_subprocess(
                script_path=Path(__file__).resolve(),
                repo_root=args.repo_root,
                args=args,
            )
        baseline_seconds = results["sequential"]["median_seconds"]
        baseline_nll = results["sequential"]["median_nll"]
        print(
            json.dumps(
                {
                    "variants": results,
                    "speedup_vs_sequential": {
                        variant: baseline_seconds / result["median_seconds"] for variant, result in results.items()
                    },
                    "relative_nll_gap": {
                        variant: (result["median_nll"] - baseline_nll) / max(abs(baseline_nll), 1)
                        for variant, result in results.items()
                    },
                },
                indent=2,
            ),
        )
        return

    if args.single_run:
        _run_single(
            args.repo_root.resolve(),
            args.device,
            args.repeats,
            args.warmup,
            args.rounds,
            args.component,
            args.num_samples,
            args.cells_per_sample,
            args.num_genes,
            args.K,
            args.spatial_affinity_epochs,
            args.nmf_variant,
            args.embedding_mini_iterations,
            args.report_nll,
            args.random_state,
        )
        return

    script_path = Path(__file__).resolve()
    current_result = _run_subprocess(script_path, args.repo_root.resolve(), args)

    payload = {"current": current_result}

    if args.baseline_ref is not None:
        with tempfile.TemporaryDirectory(prefix="popari_benchmark_") as temp_dir:
            baseline_root = Path(temp_dir) / "baseline"
            _export_git_ref(args.repo_root.resolve(), args.baseline_ref, baseline_root)
            baseline_result = _run_subprocess(script_path, baseline_root, args)
        payload["baseline"] = baseline_result
        payload["speedup_vs_baseline"] = baseline_result["median_seconds"] / current_result["median_seconds"]
        payload["slowdown_vs_baseline"] = current_result["median_seconds"] / baseline_result["median_seconds"]

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
