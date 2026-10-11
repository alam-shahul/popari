"""Generate raw replicates for one scMultiSim benchmark configuration."""

import hydra
from omegaconf import DictConfig
from scmultisim_benchmark import experiment_dir, generate_raw_scmultisim_outputs

from popari.benchmark import prepare_scmultisim_case


@hydra.main(config_path="pkg://scmultisim.config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Generate the raw benchmark inputs without training a model."""

    raw_paths = generate_raw_scmultisim_outputs(cfg)
    for path in raw_paths:
        print(f"saved raw scMultiSim replicate: {path}")
    processed_path = prepare_scmultisim_case(raw_paths, experiment_dir(cfg) / "processed_dataset.h5ad")
    print(f"saved canonical scMultiSim dataset: {processed_path}")


if __name__ == "__main__":
    main()
