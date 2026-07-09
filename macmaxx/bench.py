from __future__ import annotations

import json
import os
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from macmaxx.backends.base import Backend, BenchSample, ensure_backend_available
from macmaxx.backends.mlx import MlxBackend
from macmaxx.backends.ollama import OllamaBackend
from macmaxx.hardware import HardwareProfile, detect_hardware
from macmaxx.trust import Trust

_TTFT_DERIVED_SOURCE = (
    "derived: prompt_tokens/prefill_tps (not observed first-token wall time); "
    "gate: streamed first-token timestamp"
)
_OLLAMA_TTFT_DERIVED_SOURCE = (
    "observed: (load_duration + prompt_eval_duration) from Ollama generate response"
)
_PEAK_MEMORY_SOURCE = "mlx get_peak_memory via --verbose (per-process)"
_OLLAMA_PEAK_MEMORY_SOURCE = "ollama does not report peak wired memory"
_ENERGY_SOURCE = "projected: active_power_w assumption / gate: sudo powermetrics"
_MLX_PREFILL_SOURCE = "timed bench samples; cold-prefill [banked]"
_SERVER_PREFILL_SOURCE = "timed bench samples; warm-prefill [cache-suspect]"
_SERVER_PROMPT_VARIATION_SOURCE = (
    "server backend prompts include a deterministic per-iteration seed to avoid "
    "identical prefill cache reuse"
)
DEFAULT_PROMPT = "Write one concise sentence about local LLM benchmarking."
DEFAULT_ACTIVE_POWER_W = 45.0
METRIC_NAMES = (
    "decode_tps",
    "prefill_tps",
    "ttft_ms",
    "peak_wired_mem_gb",
    "energy_j_per_token",
)


@dataclass(frozen=True)
class MetricStats:
    minimum: float
    p50: float
    mean: float
    maximum: float
    stddev: float
    count: int


@dataclass(frozen=True)
class BenchResult:
    path: Path
    payload: dict[str, Any]


def backend_for_name(name: str, model: str | None = None) -> Backend:
    if name == "mlx":
        return MlxBackend()
    if name == "ollama":
        return OllamaBackend(model=model)
    from macmaxx.backends.base import BackendUnavailable

    raise BackendUnavailable(name, "supported backends: mlx, ollama")


def runs_root() -> Path:
    override = os.environ.get("MACMAXX_RUNS_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / "vault" / "runs"


def default_run_dir() -> Path:
    return runs_root() / "macmaxx"


def summarize_values(values: list[float]) -> MetricStats:
    if not values:
        raise ValueError("cannot summarize an empty metric series")
    return MetricStats(
        minimum=min(values),
        p50=statistics.median(values),
        mean=statistics.fmean(values),
        maximum=max(values),
        stddev=statistics.pstdev(values) if len(values) > 1 else 0.0,
        count=len(values),
    )


def summarize_optional_values(values: list[float | None]) -> MetricStats | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return summarize_values(present)


def summarize_samples(samples: list[BenchSample]) -> dict[str, MetricStats | None]:
    return {
        "decode_tps": summarize_values([sample.decode_tps for sample in samples]),
        "prefill_tps": summarize_values([sample.prefill_tps for sample in samples]),
        "ttft_ms": summarize_values([sample.ttft_ms for sample in samples]),
        "peak_wired_mem_gb": summarize_optional_values(
            [sample.peak_wired_mem_gb for sample in samples]
        ),
    }


def run_bench(
    backend: Backend,
    model: str,
    iterations: int = 3,
    n_predict: int = 64,
    prompt: str = DEFAULT_PROMPT,
    run_dir: Path | None = None,
    hardware: HardwareProfile | None = None,
    active_power_w: float = DEFAULT_ACTIVE_POWER_W,
) -> BenchResult:
    if iterations <= 0:
        raise ValueError("iterations must be greater than 0")
    if n_predict <= 0:
        raise ValueError("n_predict must be greater than 0")
    if active_power_w <= 0:
        raise ValueError("active_power_w must be greater than 0")

    resolved_run_dir = default_run_dir() if run_dir is None else run_dir
    ensure_backend_available(backend)
    warmup = backend.run_decode(
        model,
        _prompt_for_iteration(backend.name, prompt, iteration=-1),
        n_predict,
    )
    if not warmup.ok:
        raise RuntimeError(warmup.err)

    samples: list[BenchSample] = []
    for iteration in range(iterations):
        sample = backend.run_decode(
            model,
            _prompt_for_iteration(backend.name, prompt, iteration=iteration),
            n_predict,
        )
        if not sample.ok:
            raise RuntimeError(sample.err)
        samples.append(sample)

    hardware_profile = hardware if hardware is not None else detect_hardware()
    stats = summarize_samples(samples)
    payload = build_result_payload(
        backend_name=backend.name,
        model=model,
        iterations=iterations,
        n_predict=n_predict,
        prompt=prompt,
        hardware=hardware_profile,
        stats=stats,
        samples=samples,
        active_power_w=active_power_w,
    )
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    epoch = int(time.time())
    path = resolved_run_dir / f"bench-{_slug(model)}-{backend.name}-{epoch}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return BenchResult(path=path, payload=payload)


def build_result_payload(
    backend_name: str,
    model: str,
    iterations: int,
    n_predict: int,
    prompt: str,
    hardware: HardwareProfile,
    stats: dict[str, MetricStats | None],
    samples: list[BenchSample] | None = None,
    active_power_w: float = DEFAULT_ACTIVE_POWER_W,
) -> dict[str, Any]:
    decode_stats = _required_stats(stats, "decode_tps")
    prefill_stats = _required_stats(stats, "prefill_tps")
    ttft_stats = _required_stats(stats, "ttft_ms")
    peak_stats = stats["peak_wired_mem_gb"]
    peak_memory_source = _peak_memory_source_for_backend(backend_name)
    sample_payloads = (
        [] if samples is None else [_sample_to_payload(sample, backend_name) for sample in samples]
    )
    energy_j_per_token = active_power_w / decode_stats.p50
    return {
        "schema": "macmaxx.bench.v1",
        "trust": "banked",
        "backend": backend_name,
        "model": model,
        "quant": infer_quant(model),
        "box": hardware.box_label(),
        "hardware": hardware.to_dict(),
        "config": {
            "timed_iterations": _tagged_number(iterations, "count", "banked", "input"),
            "warmup_iterations": _tagged_number(1, "count", "banked", "fixed iter1 protocol"),
            "n_predict": _tagged_number(n_predict, "tokens", "banked", "input"),
            "active_power_w": _tagged_number(active_power_w, "W", "projected", _ENERGY_SOURCE),
            "prompt": prompt,
            "prompt_variation": _prompt_variation_payload(backend_name),
        },
        "metrics": {
            "decode_tps": _stats_to_payload(decode_stats, "tok/s"),
            "prefill_tps": _stats_to_payload(
                prefill_stats,
                "tok/s",
                source=_prefill_source_for_backend(backend_name),
                method=_prefill_source_for_backend(backend_name),
            ),
            "ttft_ms": _stats_to_payload(
                ttft_stats,
                "ms",
                source=_ttft_source_for_backend(backend_name),
                method=_ttft_source_for_backend(backend_name),
                trust=_ttft_trust_for_backend(backend_name),
            ),
            "peak_wired_mem_gb": _stats_to_payload(
                peak_stats,
                "GB",
                source=peak_memory_source,
                method=peak_memory_source,
                trust="suspect" if peak_stats is None else "banked",
            ),
            "energy_j_per_token": _single_metric_payload(
                energy_j_per_token,
                "J/token",
                "projected",
                _ENERGY_SOURCE,
                method=_ENERGY_SOURCE,
            ),
        },
        "samples": sample_payloads,
    }


def print_bench_human(result: BenchResult) -> str:
    metrics = result.payload["metrics"]
    lines = [
        f"macmaxx bench result: {result.path}",
        f"model: {result.payload['model']}",
        f"backend: {result.payload['backend']}",
    ]
    active_power = result.payload["config"]["active_power_w"]
    lines.append(
        f"active_power_w: {_format_value(active_power['value'])} {active_power['unit']} "
        f"[{active_power['trust']}/{active_power['source']}]"
    )
    for metric in METRIC_NAMES:
        metric_payload = metrics[metric]
        p50 = metric_payload["p50"]
        mean = metric_payload["mean"]
        unit = p50["unit"]
        trust = p50["trust"]
        lines.append(
            f"{metric}: p50={_format_value(p50['value'])} {unit} [{trust}], "
            f"mean={_format_value(mean['value'])} {unit} [{mean['trust']}]"
        )
    return "\n".join(lines)


def infer_quant(model: str) -> str:
    lowered = model.lower()
    for pattern in (r"\bq[2-8]_k_[a-z]\b", r"\bq[2-8]\b", r"\b[248]bit\b", r"\bfp16\b", r"\bf16\b"):
        match = re.search(pattern, lowered)
        if match is not None:
            return match.group(0)
    return "-"


def _stats_to_payload(
    stats: MetricStats | None,
    unit: str,
    source: str = "timed bench samples",
    method: str | None = None,
    trust: Trust = "banked",
) -> dict[str, Any]:
    if stats is None:
        empty_payload: dict[str, Any] = {
            "min": _tagged_number(None, unit, trust, source),
            "p50": _tagged_number(None, unit, trust, source),
            "mean": _tagged_number(None, unit, trust, source),
            "max": _tagged_number(None, unit, trust, source),
            "stddev": _tagged_number(None, unit, trust, source),
            "count": _tagged_number(0, "samples", trust, source),
        }
        if method is not None:
            empty_payload["method"] = method
        return empty_payload

    payload: dict[str, Any] = {
        "min": _tagged_number(stats.minimum, unit, trust, source),
        "p50": _tagged_number(stats.p50, unit, trust, source),
        "mean": _tagged_number(stats.mean, unit, trust, source),
        "max": _tagged_number(stats.maximum, unit, trust, source),
        "stddev": _tagged_number(stats.stddev, unit, trust, source),
        "count": _tagged_number(stats.count, "samples", trust, source),
    }
    if method is not None:
        payload["method"] = method
    return payload


def _single_metric_payload(
    value: float,
    unit: str,
    trust: Trust,
    source: str,
    method: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "min": _tagged_number(value, unit, trust, source),
        "p50": _tagged_number(value, unit, trust, source),
        "mean": _tagged_number(value, unit, trust, source),
        "max": _tagged_number(value, unit, trust, source),
        "stddev": _tagged_number(0.0, unit, trust, source),
        "count": _tagged_number(1, "derived", trust, source),
    }
    if method is not None:
        payload["method"] = method
    return payload


def _sample_to_payload(sample: BenchSample, backend_name: str) -> dict[str, Any]:
    peak_memory_source = (
        _OLLAMA_PEAK_MEMORY_SOURCE if sample.peak_wired_mem_gb is None else _PEAK_MEMORY_SOURCE
    )
    peak_memory_trust: Trust = "suspect" if sample.peak_wired_mem_gb is None else "banked"
    return {
        "decode_tps": _tagged_number(sample.decode_tps, "tok/s", "banked", "timed bench sample"),
        "prefill_tps": _tagged_number(
            sample.prefill_tps,
            "tok/s",
            "banked",
            _prefill_source_for_backend(backend_name),
        ),
        "ttft_ms": _tagged_number(
            sample.ttft_ms,
            "ms",
            _ttft_trust_for_backend(backend_name),
            _ttft_source_for_backend(backend_name),
        ),
        "peak_wired_mem_gb": _tagged_number(
            sample.peak_wired_mem_gb,
            "GB",
            peak_memory_trust,
            peak_memory_source,
        ),
        "n_predict": _tagged_number(sample.n_predict, "tokens", "banked", "input"),
    }


def _required_stats(stats: dict[str, MetricStats | None], metric: str) -> MetricStats:
    metric_stats = stats[metric]
    if metric_stats is None:
        raise ValueError(f"required metric has no samples: {metric}")
    return metric_stats


def _ttft_source_for_backend(backend_name: str) -> str:
    if backend_name == "ollama":
        return _OLLAMA_TTFT_DERIVED_SOURCE
    return _TTFT_DERIVED_SOURCE


def _ttft_trust_for_backend(backend_name: str) -> Trust:
    if backend_name == "ollama":
        return "banked"
    return "projected"


def _peak_memory_source_for_backend(backend_name: str) -> str:
    if backend_name == "ollama":
        return _OLLAMA_PEAK_MEMORY_SOURCE
    return _PEAK_MEMORY_SOURCE


def _prefill_source_for_backend(backend_name: str) -> str:
    if backend_name == "mlx":
        return _MLX_PREFILL_SOURCE
    return _SERVER_PREFILL_SOURCE


def _prompt_for_iteration(backend_name: str, prompt: str, iteration: int) -> str:
    if backend_name == "mlx":
        return prompt
    return f"{prompt}\n\nmacmaxx_iteration_seed: {iteration}"


def _prompt_variation_payload(backend_name: str) -> dict[str, Any]:
    if backend_name == "mlx":
        return {
            "value": "none",
            "unit": "prompt",
            "trust": "banked",
            "source": "mlx subprocess invocations are cold per call",
        }
    return {
        "value": "per-iteration deterministic seed suffix",
        "unit": "prompt",
        "trust": "banked",
        "source": _SERVER_PROMPT_VARIATION_SOURCE,
    }


def _tagged_number(
    value: float | int | None,
    unit: str,
    trust: Trust,
    source: str,
) -> dict[str, Any]:
    return {"value": value, "unit": unit, "trust": trust, "source": source}


def _format_value(value: Any) -> str:
    if isinstance(value, int | float):
        return f"{value:.4f}"
    return "-"


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")
    return slug or "model"
