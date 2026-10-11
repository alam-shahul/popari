import json
from types import SimpleNamespace

import popari.benchmark.profiling as profiling
from popari.benchmark import ResourceProfiler, save_resource_metrics


def test_cpu_resource_profiler_records_runtime_and_rss(monkeypatch, tmp_path):
    times = iter((10.0, 12.5))
    monkeypatch.setattr(profiling.time, "perf_counter", lambda: next(times))
    monkeypatch.setattr(
        profiling.resource,
        "getrusage",
        lambda _scope: SimpleNamespace(ru_maxrss=2048),
    )

    profiler = ResourceProfiler(enabled=True, device="cpu")
    profiler.start()
    metrics = profiler.stop(success=True)
    values = metrics.with_dataset(num_observations=100, num_samples=2, num_genes=20)

    assert values["pipeline_runtime_seconds"] == 2.5
    assert values["peak_cpu_rss_bytes"] == 2048 * 1024
    assert values["peak_gpu_allocated_bytes"] == 0
    assert values["peak_gpu_reserved_bytes"] == 0
    assert values["observations_per_second"] == 40

    output_path = save_resource_metrics(tmp_path / "resource_metrics.json", values)
    assert json.loads(output_path.read_text()) == values


def test_disabled_resource_profiler_is_a_noop():
    profiler = ResourceProfiler(enabled=False, device="cuda")
    profiler.start()
    assert profiler.stop(success=True) is None
