"""Resource measurements for isolated benchmark training processes."""

from __future__ import annotations

import json
import os
import resource
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class ResourceMetrics:
    """End-to-end resource measurements for one benchmark command."""

    pipeline_runtime_seconds: float
    peak_cpu_rss_bytes: int
    peak_gpu_allocated_bytes: int
    peak_gpu_reserved_bytes: int
    success: bool
    hostname: str
    slurm_job_id: str | None
    gpu_name: str | None
    git_commit: str | None
    command: list[str]

    def to_dict(self) -> dict:
        """Return a JSON-compatible representation."""

        return asdict(self)

    def with_dataset(self, *, num_observations: int, num_samples: int, num_genes: int) -> dict:
        """Return serializable metrics augmented with dataset dimensions."""

        values = self.to_dict()
        values.update(
            {
                "num_observations": int(num_observations),
                "num_samples": int(num_samples),
                "num_genes": int(num_genes),
                "observations_per_second": float(num_observations / self.pipeline_runtime_seconds),
            },
        )
        return values


class ResourceProfiler:
    """Measure one in-process training pipeline using PyTorch counters."""

    def __init__(self, *, enabled: bool, device: str):
        self.enabled = bool(enabled)
        self.device = str(device)
        self._uses_cuda = self.enabled and self.device.startswith("cuda") and torch.cuda.is_available()
        self._start_time: float | None = None
        self._metrics: ResourceMetrics | None = None

    def start(self) -> None:
        """Reset counters and start the wall timer."""

        if not self.enabled:
            return
        if self._uses_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._start_time = time.perf_counter()

    def stop(self, *, success: bool, workdir: str | Path | None = None) -> ResourceMetrics | None:
        """Stop profiling and return the observed resources."""

        if not self.enabled:
            return None
        if self._start_time is None:
            return None
        if self._metrics is not None:
            return self._metrics
        if self._uses_cuda:
            torch.cuda.synchronize()
        runtime = time.perf_counter() - self._start_time
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        gpu_name = torch.cuda.get_device_name() if self._uses_cuda else None
        self._metrics = ResourceMetrics(
            pipeline_runtime_seconds=runtime,
            peak_cpu_rss_bytes=peak_rss,
            peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated()) if self._uses_cuda else 0,
            peak_gpu_reserved_bytes=int(torch.cuda.max_memory_reserved()) if self._uses_cuda else 0,
            success=bool(success),
            hostname=socket.gethostname(),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            gpu_name=gpu_name,
            git_commit=_git_commit(workdir),
            command=list(sys.argv),
        )
        return self._metrics


def _git_commit(workdir: str | Path | None) -> str | None:
    if workdir is None:
        return None
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=workdir,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def save_resource_metrics(path: str | Path, metrics: dict) -> Path:
    """Atomically save one resource profile."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(path)
    return path


__all__ = [ResourceMetrics.__name__, ResourceProfiler.__name__, save_resource_metrics.__name__]
