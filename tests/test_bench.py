from pathlib import Path

from macmaxx.backends.base import BenchSample
from macmaxx.bench import run_bench, summarize_values
from macmaxx.hardware import HardwareProfile, TaggedValue


class MockBackend:
    install_hint = "mock backend is test-only"

    def __init__(self, samples: list[BenchSample], name: str = "mock") -> None:
        self.name = name
        self.samples = samples
        self.index = 0
        self.prompts: list[str] = []

    def available(self) -> bool:
        return True

    def run_decode(self, model: str, prompt: str, n_predict: int) -> BenchSample:
        del model, n_predict
        self.prompts.append(prompt)
        sample = self.samples[self.index]
        self.index += 1
        return sample


def test_dispersion_math() -> None:
    stats = summarize_values([10.0, 20.0, 30.0])
    assert stats.minimum == 10.0
    assert stats.p50 == 20.0
    assert stats.mean == 20.0
    assert stats.maximum == 30.0
    assert round(stats.stddev, 4) == 8.165
    assert stats.count == 3


def test_run_bench_writes_tagged_payload(tmp_path: Path) -> None:
    backend = MockBackend(
        [
            _sample(1.0),
            _sample(10.0),
            _sample(20.0),
            _sample(30.0),
        ],
        name="mlx",
    )
    result = run_bench(
        backend=backend,
        model="mock-4bit",
        iterations=3,
        n_predict=8,
        run_dir=tmp_path,
        hardware=_hardware(),
    )

    assert result.path.exists()
    assert result.payload["trust"] == "banked"
    assert result.payload["metrics"]["decode_tps"]["p50"]["value"] == 20.0
    assert result.payload["metrics"]["decode_tps"]["p50"]["trust"] == "banked"
    assert (
        result.payload["metrics"]["ttft_ms"]["method"]
        == "derived: prompt_tokens/prefill_tps (not observed first-token wall time); "
        "gate: streamed first-token timestamp"
    )
    assert result.payload["metrics"]["ttft_ms"]["p50"]["trust"] == "projected"
    assert (
        result.payload["metrics"]["peak_wired_mem_gb"]["method"]
        == "mlx get_peak_memory via --verbose (per-process)"
    )
    assert result.payload["config"]["active_power_w"]["value"] == 45.0
    assert result.payload["config"]["active_power_w"]["trust"] == "projected"
    assert result.payload["metrics"]["energy_j_per_token"]["p50"]["value"] == 2.25
    assert result.payload["metrics"]["energy_j_per_token"]["p50"]["trust"] == "projected"
    assert (
        result.payload["metrics"]["energy_j_per_token"]["method"]
        == "projected: active_power_w assumption / gate: sudo powermetrics"
    )
    assert result.payload["config"]["n_predict"]["value"] == 8
    assert len(result.payload["samples"]) == 3
    assert result.payload["samples"][0]["decode_tps"]["value"] == 10.0
    assert result.payload["samples"][0]["ttft_ms"]["trust"] == "projected"


def test_run_bench_varies_server_prompts_and_marks_prefill_cache_suspect(
    tmp_path: Path,
) -> None:
    backend = MockBackend(
        [
            _sample(1.0),
            _sample(10.0),
            _sample(20.0),
        ],
        name="ollama",
    )

    result = run_bench(
        backend=backend,
        model="mock-4bit",
        iterations=2,
        n_predict=8,
        run_dir=tmp_path,
        hardware=_hardware(),
    )

    assert len(backend.prompts) == 3
    assert len(set(backend.prompts)) == 3
    assert backend.prompts[0].endswith("macmaxx_iteration_seed: -1")
    assert backend.prompts[1].endswith("macmaxx_iteration_seed: 0")
    assert backend.prompts[2].endswith("macmaxx_iteration_seed: 1")
    assert (
        result.payload["metrics"]["prefill_tps"]["method"]
        == "timed bench samples; warm-prefill [cache-suspect]"
    )
    assert (
        result.payload["samples"][0]["prefill_tps"]["source"]
        == "timed bench samples; warm-prefill [cache-suspect]"
    )
    assert result.payload["metrics"]["ttft_ms"]["p50"]["trust"] == "banked"
    assert result.payload["samples"][0]["ttft_ms"]["trust"] == "banked"


def _sample(decode_tps: float) -> BenchSample:
    return BenchSample(
        decode_tps=decode_tps,
        prefill_tps=100.0,
        ttft_ms=10.0,
        peak_wired_mem_gb=1.0,
        n_predict=8,
        ok=True,
        err="",
    )


def _hardware() -> HardwareProfile:
    return HardwareProfile(
        chip=TaggedValue("Apple Test", "measured", "banked"),
        model=TaggedValue("Mac Test", "measured", "banked"),
        ram_gb=TaggedValue(128.0, "measured", "banked", unit="GB"),
        performance_cores=TaggedValue(12, "measured", "banked", unit="cores"),
        efficiency_cores=TaggedValue(4, "measured", "banked", unit="cores"),
        memory_bandwidth_gbps=TaggedValue(
            None,
            "projected",
            "projected",
            unit="GB/s",
            note="spec-sheet placeholder; iter2 gate: membw_read",
        ),
    )
