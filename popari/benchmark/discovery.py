"""Dataset discovery and task indexing for simulation benchmarks."""

from pathlib import Path


def discover_datasets(data_root: Path) -> list[Path]:
    """Return every dataset in one generated simulation collection."""

    datasets = sorted(data_root.glob("*/processed_dataset.h5ad"), key=lambda path: path.parent.name)
    if not datasets:
        raise ValueError(
            f"No simulation datasets found directly under {data_root}. "
            "Pass a leaf collection directory such as 'sig_y_scale_1.0'.",
        )
    return datasets


def resolve_task(
    datasets: list[Path],
    model_random_states: list[int],
    task_index: int,
) -> tuple[Path, int]:
    """Map one array index to a dataset and model random state."""

    num_tasks = len(datasets) * len(model_random_states)
    if not 0 <= task_index < num_tasks:
        raise ValueError(f"task index must be between 0 and {num_tasks - 1}; got {task_index}.")
    dataset_index, seed_index = divmod(task_index, len(model_random_states))
    return datasets[dataset_index], model_random_states[seed_index]


__all__ = [discover_datasets.__name__, resolve_task.__name__]
