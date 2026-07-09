from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from macmaxx.backends.base import Backend, BenchSample, ensure_backend_available
from macmaxx.backends.mlx import MlxBackend
from macmaxx.hardware import HardwareProfile, detect_hardware

RUN_DIR = Path("/Users/kingme/vault/runs/macmaxx")
DEFAULT_PROMPT = "Write one concise sentence about local LLM benchmarking."
METRIC_NAMES = ("decode_tps", "prefill_tps", "ttft_ms", "peak_wired_mem_gb")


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


def backend_for_name(name: str) -> Backend:
    if name == "mlx":
        return MlxBackend()
    from macmaxx.backends.base import BackendUnavailable

    raise BackendUnavailable(name, "supported iteration-1 backend: mlx")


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


def summarize_samples(samples: list[BenchSample]) -> dict[str, MetricStats]:
    return {
        "decode_tps": summarize_values([sample.decode_tps for sample in samples]),
        "prefill_tps": summarize_values([sample.prefill_tps for sample in samples]),
        "ttft_ms": summarize_values([sample.ttft_ms for sample in samples]),
        "peak_wired_mem_gb": summarize_values([sample.peak_wired_mem_gb for sample in samples]),
    }


def run_bench(
    backend: Backend,
    model: str,
    iterations: int = 3,
    n_predict: int = 64,
    prompt: str = DEFAULT_PROMPT,
    run_dir: Path = RUN_DIR,
    hardware: HardwareProfile | None = None,
) -> BenchResult:
    if iterations <= 0:
        raise ValueError("iterations must be greater than 0")
    if n_predict <= 0:
        raise ValueError("n_predict must be greater than 0")

    ensure_backend_available(backend)
    warmup = backend.run_decode(model, prompt, n_predict)
    if not warmup.ok:
        raise RuntimeError(warmup.err)

    samples: list[BenchSample] = []
    for _ in range(iterations):
        sample = backend.run_decode(model, prompt, n_predict)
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
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    epoch = int(time.time())
    path = run_dir / f"bench-{_slug(model)}-{backend.name}-{epoch}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return BenchResult(path=path, payload=payload)


def build_result_payload(
    backend_name: str,
    model: str,
    iterations: int,
    n_predict: int,
    prompt: str,
    hardware: HardwareProfile,
    stats: dict[str, MetricStats],
) -> dict[str, Any]:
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
            "prompt": prompt,
        },
        "metrics": {
            "decode_tps": _stats_to_payload(stats["decode_tps"], "tok/s"),
            "prefill_tps": _stats_to_payload(stats["prefill_tps"], "tok/s"),
            "ttft_ms": _stats_to_payload(stats["ttft_ms"], "ms"),
            "peak_wired_mem_gb": _stats_to_payload(
                stats["peak_wired_mem_gb"],
                "GB",
                method="vm_stat wired delta during mlx_lm.generate process",
            ),
        },
    }


def print_bench_human(result: BenchResult) -> str:
    metrics = result.payload["metrics"]
    lines = [
        f"macmaxx bench result: {result.path}",
        f"model: {result.payload['model']}",
        f"backend: {result.payload['backend']}",
    ]
    for metric in METRIC_NAMES:
        metric_payload = metrics[metric]
        p50 = metric_payload["p50"]
        mean = metric_payload["mean"]
        unit = p50["unit"]
        trust = p50["trust"]
        lines.append(
            f"{metric}: p50={p50['value']:.4f} {unit} [{trust}], "
            f"mean={mean['value']:.4f} {unit} [{mean['trust']}]"
        )
    return "\n".join(lines)


def infer_quant(model: str) -> str:
    lowered = model.lower()
    for pattern in (r"\bq[2-8]_k_[a-z]\b", r"\bq[2-8]\b", r"\b[248]bit\b", r"\bfp16\b", r"\bf16\b"):
        match = re.search(pattern, lowered)
        if match is not None:
            return match.group(0)
    return "-"


def _stats_to_payload(stats: MetricStats, unit: str, method: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "min": _tagged_number(stats.minimum, unit, "banked", "timed bench samples"),
        "p50": _tagged_number(stats.p50, unit, "banked", "timed bench samples"),
        "mean": _tagged_number(stats.mean, unit, "banked", "timed bench samples"),
        "max": _tagged_number(stats.maximum, unit, "banked", "timed bench samples"),
        "stddev": _tagged_number(stats.stddev, unit, "banked", "timed bench samples"),
        "count": _tagged_number(stats.count, "samples", "banked", "timed bench samples"),
    }
    if method is not None:
        payload["method"] = method
    return payload


def _tagged_number(value: float | int, unit: str, trust: str, source: str) -> dict[str, Any]:
    return {"value": value, "unit": unit, "trust": trust, "source": source}


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")
    return slug or "model"
