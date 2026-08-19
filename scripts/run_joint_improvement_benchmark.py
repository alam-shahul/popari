"""Run one method/dataset pair from the rounded-count joint-improvement
benchmark."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse

BENCHMARK_NAME = "joint-improvement-rounded-k11"
METHODS = ("popari", "nmf", "spicemix-j", "spicemix-d", "stamp", "inspire")
SAMPLE_NAMES = (
    "progenitor_0",
    "layer_0",
    "progenitor_1",
    "layer_1",
    "progenitor_2",
    "layer_2",
    "progenitor_3",
    "layer_3",
    "progenitor_4",
    "layer_4",
)
DEFAULT_DATA_ROOT = Path(
    "/work/magroup/shahula/spatiotemporal_transcriptomics_integration/data/synthetic_cortex/"
    "popari_stamp_inspire_rounded_sweep",
)
DEFAULT_RESULT_ROOT = Path(
    "/work/magroup/shahula/spatiotemporal_transcriptomics_integration/data/synthetic_cortex/"
    "popari_stamp_inspire_rounded_sweep_results_k11",
)
DEFAULT_INSPIRE_REPO = Path("/work/magroup/shahula/spatiotemporal_transcriptomics_integration/INSPIRE")
METHOD_LABELS = {
    "popari": "Popari",
    "nmf": "NMF",
    "spicemix-j": "SpiceMix-J",
    "spicemix-d": "SpiceMix-D",
    "stamp": "STAMP",
    "inspire": "INSPIRE",
}


def discover_datasets(data_root: Path) -> list[Path]:
    """Return the 20 generated datasets in stable UUID order."""

    datasets = sorted(data_root.glob("*/processed_dataset.h5ad"), key=lambda path: path.parent.name)
    if len(datasets) != 20:
        raise ValueError(f"Expected 20 generated datasets under {data_root}; found {len(datasets)}.")
    return datasets


def prepare_inspire_input(source_path: Path, destination_path: Path) -> Path:
    """Create an INSPIRE input with raw counts and normalized encoder data."""

    dataset = ad.read_h5ad(source_path)
    if "counts" not in dataset.layers:
        raise KeyError("INSPIRE requires raw counts in `adata.layers['counts']`.")
    counts = sparse.csr_array(dataset.layers["counts"])
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if np.any(totals == 0):
        raise ValueError("INSPIRE input contains an observation with zero total counts.")
    dataset.X = counts.copy()
    sc.pp.normalize_total(dataset, target_sum=10_000)
    sc.pp.log1p(dataset)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_h5ad(destination_path)
    return destination_path


def _benchmark_overrides(method: str, dataset_id: str) -> list[str]:
    return [
        f"+benchmark.name={BENCHMARK_NAME}",
        f"+benchmark.method={METHOD_LABELS[method]}",
        f"+benchmark.dataset_id={dataset_id}",
    ]


def _popari_command(
    method: str,
    dataset_path: Path,
    result_root: Path,
    repo_root: Path,
) -> list[str]:
    dataset_id = dataset_path.parent.name
    command = [
        sys.executable,
        str(repo_root / "scripts" / "train.py"),
        f"data.dataset_path={dataset_path}",
        "model.K=11",
        "model.initialization_method=leiden_fast",
        "model.random_state=0",
        "model.lambda_Sigma_x_inv=1e-4",
        "training.spatial_preiterations=0",
        "dtype=float64",
        "initial_device=cuda",
        "torch_device=cuda",
        f"output_dir={result_root / method / dataset_id}",
        "tracking.enabled=true",
        "tracking.upload_results=false",
        "tracking.entity=popari",
        "tracking.project=revisions",
        f"tracking.group={BENCHMARK_NAME}",
        "verbose=1",
        *_benchmark_overrides(method, dataset_id),
    ]
    if method == "popari":
        samples = ",".join(SAMPLE_NAMES)
        command.extend(
            [
                "model.groups=disjoint",
                f"model.regularization_groups={{all:[{samples}]}}",
                "model.lambda_Sigma_bar=1e-4",
                "training.nmf_iterations=10",
                "training.iterations=200",
            ],
        )
    elif method == "spicemix-j":
        command.extend(
            [
                "model.groups=null",
                "model.regularization_groups=null",
                "model.lambda_Sigma_bar=0",
                "training.nmf_iterations=10",
                "training.iterations=200",
            ],
        )
    elif method == "spicemix-d":
        command.extend(
            [
                "model.groups=disjoint",
                "model.regularization_groups=null",
                "model.lambda_Sigma_bar=0",
                "training.nmf_iterations=10",
                "training.iterations=200",
            ],
        )
    elif method == "nmf":
        command.extend(
            [
                "model.groups=null",
                "model.regularization_groups=null",
                "model.lambda_Sigma_bar=0",
                "training.nmf_iterations=500",
                "training.iterations=0",
            ],
        )
    else:
        raise ValueError(f"Unsupported Popari-family method: {method}")
    return command


def build_command(
    method: str,
    dataset_path: Path,
    result_root: Path,
    repo_root: Path,
    inspire_repo: Path,
) -> tuple[list[str], Path]:
    """Build the subprocess command and working directory for one run."""

    if method not in METHODS:
        raise ValueError(f"method must be one of: {', '.join(METHODS)}.")
    dataset_id = dataset_path.parent.name
    if method in {"popari", "nmf", "spicemix-j", "spicemix-d"}:
        return _popari_command(method, dataset_path, result_root, repo_root), repo_root
    if method == "stamp":
        result_path = result_root / method / dataset_id / "result.h5ad"
        return (
            [
                sys.executable,
                str(repo_root / "scripts" / "run_stamp.py"),
                "--dataset-path",
                str(dataset_path),
                "--result-path",
                str(result_path),
                "--n-topics",
                "11",
                "--device",
                "cuda",
                "--max-epochs",
                "200",
                "--min-epochs",
                "50",
                "--random-state",
                "0",
                "--use-wandb",
                "--wandb-entity",
                "popari",
                "--wandb-project",
                "revisions",
                "--wandb-group",
                BENCHMARK_NAME,
                "--benchmark-name",
                BENCHMARK_NAME,
                "--dataset-id",
                dataset_id,
            ],
            repo_root,
        )

    result_directory = result_root / method / dataset_id
    return (
        [
            "uv",
            "run",
            "--project",
            str(inspire_repo),
            "python",
            "-m",
            "inspire.experiment",
            f"data.dataset_path={dataset_path}",
            "model.n_spatial_factors=11",
            "model.n_training_steps=5000",
            "random_state=0",
            "runtime.device=cuda",
            f"runtime.output_dir={result_directory}",
            "tracking.entity=popari",
            "tracking.project=revisions",
            f"tracking.group={BENCHMARK_NAME}",
            "tracking.upload_results=false",
            f"+benchmark.name={BENCHMARK_NAME}",
            "+benchmark.method=INSPIRE",
            f"+benchmark.dataset_id={dataset_id}",
        ],
        inspire_repo,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--task-index", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--inspire-repo", type=Path, default=DEFAULT_INSPIRE_REPO)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_index = args.task_index
    if task_index is None:
        task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
    datasets = discover_datasets(args.data_root.resolve())
    if not 0 <= task_index < len(datasets):
        raise ValueError(f"task index must be between 0 and {len(datasets) - 1}; got {task_index}.")

    dataset_path = datasets[task_index]
    if args.method == "inspire":
        prepared_path = (
            args.result_root.resolve() / "_inputs" / "inspire" / dataset_path.parent.name / dataset_path.name
        )
        if not args.dry_run:
            prepare_inspire_input(dataset_path, prepared_path)
        dataset_path = prepared_path

    repo_root = Path(__file__).resolve().parents[1]
    command, workdir = build_command(
        args.method,
        dataset_path,
        args.result_root.resolve(),
        repo_root,
        args.inspire_repo.resolve(),
    )
    if args.dry_run:
        print(shlex.join(command))
        return
    subprocess.run(command, cwd=workdir, check=True)


if __name__ == "__main__":
    main()
