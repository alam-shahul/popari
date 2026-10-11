"""Load and validate simulation benchmark configurations."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

_SUPPORTED_BACKENDS = {"popari", "stamp", "inspire", "nsf"}
_REQUIRED_GLOBAL_FIELDS = (
    "tracking.enabled",
    "tracking.upload_results",
    "tracking.entity",
    "tracking.project",
    "runtime.device",
    "runtime.dtype",
    "runtime.verbose",
)
_REQUIRED_BACKEND_FIELDS = {
    "popari": ("model", "training"),
    "stamp": (
        "model.K",
        "model.counts_layer",
        "model.batch_key",
        "model.gene_likelihood",
        "training.max_epochs",
        "training.min_epochs",
        "training.learning_rate",
        "training.batch_size",
    ),
    "inspire": ("model.n_spatial_factors", "model.n_training_steps"),
    "nsf": (
        "model.n_factors",
        "model.counts_layer",
        "model.likelihood",
        "model.initialization_shrinkage",
        "training.learning_rate",
        "training.max_epochs",
        "training.status_frequency",
        "training.posterior_samples",
    ),
}


def validate_benchmark_config(config: DictConfig) -> None:
    """Validate fields shared by simulation benchmark runners."""

    if not config.get("name"):
        raise ValueError("Benchmark config must define a non-empty `name`.")
    for path in _REQUIRED_GLOBAL_FIELDS:
        if OmegaConf.select(config, path) is None:
            raise ValueError(f"Benchmark config must define `{path}`.")

    seeds = list(config.get("model_random_states") or [])
    if not seeds:
        raise ValueError("Benchmark config must define at least one model random state.")
    if any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("Benchmark model random states must be integers.")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Benchmark model random states must be unique.")

    methods = config.get("methods")
    if not methods:
        raise ValueError("Benchmark config must define at least one method.")
    labels = []
    for method_name, method in methods.items():
        label = method.get("label")
        if not label:
            raise ValueError(f"Benchmark method {method_name!r} must define a label.")
        labels.append(label)
        backend = method.get("backend")
        if backend not in _SUPPORTED_BACKENDS:
            raise ValueError(f"Benchmark method {method_name!r} has unsupported backend {backend!r}.")
        expected_results = list(method.get("expected_results") or [])
        if not expected_results:
            raise ValueError(f"Benchmark method {method_name!r} must define expected results.")
        if any(not isinstance(path, str) or not path for path in expected_results):
            raise ValueError(f"Benchmark method {method_name!r} has an invalid expected result path.")
        for path in _REQUIRED_BACKEND_FIELDS[backend]:
            if OmegaConf.select(method, path) is None:
                raise ValueError(f"Benchmark method {method_name!r} must define `{path}`.")
    if len(labels) != len(set(labels)):
        raise ValueError("Benchmark method labels must be unique.")


def load_benchmark_config(repo_root: str | Path, name: str) -> DictConfig:
    """Compose and validate one benchmark configuration by name."""

    repo_root = Path(repo_root).resolve()
    with initialize_config_dir(version_base="1.3", config_dir=str(repo_root / "configs")):
        config = compose(config_name=f"benchmark/{name}")
    validate_benchmark_config(config)
    return config
