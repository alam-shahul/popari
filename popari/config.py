"""Helpers for deterministic result configuration identities."""

import hashlib
import uuid
from collections.abc import Iterable

from omegaconf import DictConfig, OmegaConf

POPARRI_RESULT_CONFIG_KEYS = (
    "data",
    "model",
    "training",
    "dtype",
    "initial_device",
    "torch_device",
)


def select_minimal_config(config: DictConfig, keys: Iterable[str]) -> DictConfig:
    """Select the configuration values that determine a result."""

    selected = OmegaConf.create({})
    for key in keys:
        OmegaConf.update(selected, key, OmegaConf.select(config, key), merge=True)
    return selected


def hash_config(config: DictConfig) -> str:
    """Return a deterministic UUID for a resolved configuration."""

    serialized = OmegaConf.to_yaml(config, resolve=True, sort_keys=True)
    digest = hashlib.md5(serialized.encode(), usedforsecurity=False).hexdigest()
    return str(uuid.UUID(digest))


__all__ = [
    "POPARRI_RESULT_CONFIG_KEYS",
    hash_config.__name__,
    select_minimal_config.__name__,
]
