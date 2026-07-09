from __future__ import annotations

import importlib
import json
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from macmaxx.backends.base import (
    Backend,
    BackendUnavailable,
    BenchSample,
    ensure_backend_available,
)
from macmaxx.bench import MetricStats, default_run_dir, summarize_samples
from macmaxx.ceiling import locate_model
from macmaxx.trust import Trust

DEFAULT_LEVELS: tuple[int, ...] = (512, 2000, 6000)
DEFAULT_ITERATIONS = 2
DEFAULT_N_PREDICT = 2
COLD_PREFILL_TAG = "cold-prefill [banked]"
SERVER_PREFILL_TAG = "warm-prefill [cache-suspect]"
PROJECTED_WARM_NOTE = (
    "warm/cached-context speed unmeasured — gate: llama-server /slots n_prompt_tokens_cache"
)
MEASURED_TPS_NOTE = (
    "MLX subprocess calls are cold-prefill invocations; measured tps values are banked; "
    "cache-warm speed is NOT measured."
)
SERVER_MEASURED_TPS_NOTE = (
    "Server backend prompts vary per timed iteration; prefill remains cache-suspect because "
    "persistent KV/cache state is not independently observed."
)
TOKENIZER_CONTEXT_SOURCE = "actual prompt token count via backend tokenizer"
WORD_COUNT_SOURCE = (
    "split() word-count proxy over varied-word bank; gate: exact token count via tokenizer"
)
WORD_COUNT_PROXY_UNIT = "tokens (word-count proxy)"
MLX_TTFT_SOURCE_NOTE = (
    "derived: prompt_tokens/prefill_tps (not observed first-token wall time); "
    "gate: streamed first-token timestamp"
)
_PROMPT_PREFIX = "Context:"
_PROMPT_SUFFIX = "Task: answer with one concise sentence about this context."

VARIED_WORD_BANK: tuple[str, ...] = (
    "ability",
    "about",
    "above",
    "accept",
    "across",
    "action",
    "active",
    "actual",
    "adapt",
    "after",
    "again",
    "against",
    "agree",
    "almost",
    "along",
    "already",
    "always",
    "amount",
    "animal",
    "answer",
    "appear",
    "apply",
    "around",
    "arrive",
    "artist",
    "aspect",
    "attack",
    "author",
    "avoid",
    "balance",
    "basic",
    "beauty",
    "before",
    "begin",
    "behind",
    "belief",
    "benefit",
    "better",
    "between",
    "beyond",
    "blanket",
    "border",
    "bottle",
    "bottom",
    "branch",
    "bright",
    "bring",
    "budget",
    "build",
    "business",
    "camera",
    "career",
    "carry",
    "cause",
    "center",
    "chance",
    "change",
    "choice",
    "circle",
    "claim",
    "clear",
    "close",
    "common",
    "company",
    "compare",
    "complete",
    "concern",
    "condition",
    "connect",
    "contain",
    "continue",
    "control",
    "correct",
    "course",
    "create",
    "culture",
    "current",
    "decide",
    "deep",
    "define",
    "degree",
    "deliver",
    "design",
    "detail",
    "develop",
    "differ",
    "direct",
    "discover",
    "discuss",
    "divide",
    "doctor",
    "early",
    "effect",
    "effort",
    "either",
    "energy",
    "engine",
    "enough",
    "entire",
    "equal",
    "escape",
    "evening",
    "exact",
    "example",
    "exist",
    "expect",
    "explain",
    "extend",
    "factor",
    "family",
    "farmer",
    "father",
    "feature",
    "field",
    "figure",
    "final",
    "follow",
    "force",
    "forest",
    "forget",
    "formal",
    "forward",
    "friend",
    "future",
    "garden",
    "general",
    "gentle",
    "global",
    "ground",
    "growth",
    "handle",
    "happen",
    "health",
    "heavy",
    "history",
    "honest",
    "human",
    "impact",
    "include",
    "indeed",
    "inside",
    "instead",
    "interest",
    "island",
    "issue",
    "itself",
    "journey",
    "keeper",
    "kitchen",
    "knowledge",
    "language",
    "large",
    "later",
    "leader",
    "learn",
    "letter",
    "level",
    "listen",
    "local",
    "market",
    "matter",
    "measure",
    "memory",
    "method",
    "middle",
    "minute",
    "modern",
    "moment",
    "mother",
    "motion",
    "nature",
    "nearly",
    "notice",
    "number",
    "object",
    "office",
    "often",
    "option",
    "order",
    "origin",
    "outside",
    "owner",
    "paper",
    "parent",
    "pattern",
    "people",
    "period",
    "person",
    "picture",
    "place",
    "plain",
    "planet",
    "please",
    "point",
    "policy",
    "power",
    "present",
    "pretty",
    "price",
    "process",
    "project",
    "proper",
    "public",
    "purpose",
    "quality",
    "quick",
    "quiet",
    "rather",
    "reach",
    "ready",
    "reason",
    "record",
    "reduce",
    "region",
    "relate",
    "remain",
    "report",
    "result",
    "return",
    "review",
    "river",
    "scale",
    "school",
    "season",
    "second",
    "section",
    "select",
    "sense",
    "series",
    "service",
    "shape",
    "short",
    "simple",
    "single",
    "skill",
    "social",
    "source",
    "space",
    "special",
    "spring",
    "stable",
    "stand",
    "state",
    "station",
    "story",
    "street",
    "strong",
    "student",
    "study",
    "summer",
    "support",
    "system",
    "table",
    "teacher",
    "team",
    "theory",
    "though",
    "through",
    "today",
    "toward",
    "travel",
    "treat",
    "truth",
    "under",
    "useful",
    "value",
    "varied",
    "version",
    "village",
    "voice",
    "whole",
    "window",
    "winter",
    "within",
    "wonder",
    "worker",
    "world",
    "writer",
)


@dataclass(frozen=True)
class KVSweepResult:
    path: Path
    payload: dict[str, Any]


@dataclass(frozen=True)
class ContextMeasurement:
    token_value: int
    token_unit: str
    token_trust: Trust
    token_source: str
    prompt_word_count: int


def parse_levels(value: str) -> tuple[int, ...]:
    levels: list[int] = []
    for part in value.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        try:
            level = int(stripped)
        except ValueError as exc:
            raise ValueError(f"invalid context level: {stripped}") from exc
        if level <= 0:
            raise ValueError(f"context level must be greater than 0: {level}")
        levels.append(level)
    if not levels:
        raise ValueError("at least one context level is required")
    return tuple(levels)


def build_varied_word_filler(target_words: int, seed: int = 0) -> str:
    if target_words <= 0:
        raise ValueError("target_words must be greater than 0")

    rng = random.Random(seed)
    words: list[str] = []
    bank = list(VARIED_WORD_BANK)
    while len(words) < target_words:
        cycle = bank.copy()
        rng.shuffle(cycle)
        remaining = target_words - len(words)
        words.extend(cycle[:remaining])
    return " ".join(words)


def build_context_prompt(ctx_tokens_approx: int, seed: int | None = None) -> str:
    if ctx_tokens_approx <= 0:
        raise ValueError("ctx_tokens_approx must be greater than 0")

    overhead_words = len(f"{_PROMPT_PREFIX} {_PROMPT_SUFFIX}".split())
    filler_words = max(1, ctx_tokens_approx - overhead_words)
    prompt_seed = ctx_tokens_approx if seed is None else seed
    filler = build_varied_word_filler(filler_words, seed=prompt_seed)
    return f"{_PROMPT_PREFIX} {filler}\n\n{_PROMPT_SUFFIX}"


def run_kv_sweep(
    backend: Backend,
    model: str,
    levels: tuple[int, ...] = DEFAULT_LEVELS,
    iterations: int = DEFAULT_ITERATIONS,
    n_predict: int = DEFAULT_N_PREDICT,
    run_dir: Path | None = None,
    epoch: int | None = None,
) -> KVSweepResult:
    if not levels:
        raise ValueError("levels must not be empty")
    if any(level <= 0 for level in levels):
        raise ValueError("all levels must be greater than 0")
    if iterations <= 0:
        raise ValueError("iterations must be greater than 0")
    if n_predict <= 0:
        raise ValueError("n_predict must be greater than 0")

    ensure_backend_available(backend)

    points: list[dict[str, Any]] = []
    for level in levels:
        points.append(_run_level(backend, model, level, iterations, n_predict))

    _attach_degradation(points)
    has_tokenizer = _all_context_counts_are_banked(points)
    fully_banked = _all_points_are_fully_banked(points)

    payload = {
        "schema": "macmaxx.kvsweep.v1",
        "trust": "banked" if fully_banked else "projected",
        "backend": backend.name,
        "model": model,
        "config": {
            "levels": [
                _tagged_number(
                    level,
                    "tokens" if has_tokenizer else WORD_COUNT_PROXY_UNIT,
                    "banked" if has_tokenizer else "projected",
                    TOKENIZER_CONTEXT_SOURCE if has_tokenizer else WORD_COUNT_SOURCE,
                )
                for level in levels
            ],
            "timed_iterations": _tagged_number(iterations, "count", "banked", "input"),
            "n_predict": _tagged_number(
                n_predict,
                "tokens",
                "banked",
                "fixed kv-sweep decode size",
            ),
            "context_token_method": {
                "value": "tokenizer" if has_tokenizer else "word-count proxy",
                "unit": "tokens" if has_tokenizer else WORD_COUNT_PROXY_UNIT,
                "trust": "banked" if has_tokenizer else "projected",
                "source": TOKENIZER_CONTEXT_SOURCE if has_tokenizer else WORD_COUNT_SOURCE,
            },
            "filler": {
                "value": "shuffled/cycled varied common English word bank",
                "unit": "prompt",
                "trust": "banked",
                "source": "macmaxx.kvsweep.VARIED_WORD_BANK",
            },
        },
        "honesty": {
            "cold_prefill_tag": _prefill_tag(backend.name),
            "projected_warm_note": PROJECTED_WARM_NOTE,
            "warm_cache": {
                "value": PROJECTED_WARM_NOTE,
                "trust": "projected",
                "source": "requires llama-server /slots n_prompt_tokens_cache",
            },
            "measured_tps_note": _measured_tps_note(backend.name),
        },
        "points": points,
    }

    resolved_run_dir = default_run_dir() if run_dir is None else run_dir
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    resolved_epoch = int(time.time()) if epoch is None else epoch
    path = resolved_run_dir / f"kvsweep-{_slug(model)}-{backend.name}-{resolved_epoch}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return KVSweepResult(path=path, payload=payload)


def print_kv_sweep_human(result: KVSweepResult) -> str:
    payload = result.payload
    context_method = payload["config"]["context_token_method"]
    context_line = (
        "ctx_tokens_approx is counted with the backend tokenizer."
        if context_method["trust"] == "banked"
        else "ctx_tokens_approx is projected from split() word count."
    )
    lines = [
        f"macmaxx kv-sweep result: {result.path}",
        f"model: {payload['model']}",
        f"backend: {payload['backend']}",
        context_line,
        f"PROJECTED: {payload['honesty']['projected_warm_note']}",
        str(payload["honesty"]["measured_tps_note"]),
        "",
        "| ctx_tokens_approx | prefill_tps | ttft_ms | decode_tps | prefill_vs_first | "
        "ttft_vs_first | decode_vs_first | tag |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for point in payload["points"]:
        if point["status"] == "error":
            lines.append(
                f"| {_point_number(point, 'ctx_tokens_approx')} | - | - | - | - | - | - | "
                f"error: {_escape_table(str(point['error']['message']))} |"
            )
            continue
        lines.append(
            f"| {_point_number(point, 'ctx_tokens_approx')} | "
            f"{_format_float(_point_number(point, 'prefill_tps'))} | "
            f"{_format_float(_point_number(point, 'ttft_ms'))} | "
            f"{_format_float(_point_number(point, 'decode_tps'))} | "
            f"{_format_ratio(_point_number(point, 'prefill_tps_vs_first'))} | "
            f"{_format_ratio(_point_number(point, 'ttft_ms_vs_first'))} | "
            f"{_format_ratio(_point_number(point, 'decode_tps_vs_first'))} | "
            f"{_escape_table(str(point['honesty']['prefill_tag']))} |"
        )
    return "\n".join(lines)


def _run_level(
    backend: Backend,
    model: str,
    level: int,
    iterations: int,
    n_predict: int,
) -> dict[str, Any]:
    context = _measure_context(backend, model, build_context_prompt(level))
    samples: list[BenchSample] = []
    try:
        for iteration in range(iterations):
            prompt = build_context_prompt(
                level,
                seed=_prompt_seed_for_iteration(backend.name, level, iteration),
            )
            context = _measure_context(backend, model, prompt)
            sample = backend.run_decode(model, prompt, n_predict)
            if not sample.ok:
                return _error_point(
                    backend.name,
                    level,
                    context,
                    sample.err or "backend returned an unsuccessful sample",
                    samples,
                )
            samples.append(sample)
    except BackendUnavailable:
        raise
    except Exception as exc:
        return _error_point(backend.name, level, context, str(exc), samples)

    stats = summarize_samples(samples)
    return _ok_point(backend.name, level, context, stats, samples)


def _ok_point(
    backend_name: str,
    level: int,
    context: ContextMeasurement,
    stats: dict[str, MetricStats | None],
    samples: list[BenchSample],
) -> dict[str, Any]:
    prefill = _required_stats(stats, "prefill_tps")
    ttft = _required_stats(stats, "ttft_ms")
    decode = _required_stats(stats, "decode_tps")
    prefill_tag = _prefill_tag(backend_name)
    source = f"p50 over backend decode calls; {prefill_tag}; varied-word bank"
    ttft_source = _ttft_source_for_backend(backend_name, source)
    return {
        "ctx_tokens_approx": _tagged_number(
            context.token_value,
            context.token_unit,
            context.token_trust,
            context.token_source,
        ),
        "prompt_word_count": _tagged_number(
            context.prompt_word_count,
            "words",
            "banked",
            "actual split() word count for generated prompt",
        ),
        "status": "ok",
        "honesty": {
            "prefill_tag": prefill_tag,
            "projected_warm_note": PROJECTED_WARM_NOTE,
            "warm_cache": {
                "value": PROJECTED_WARM_NOTE,
                "trust": "projected",
                "source": "requires llama-server /slots n_prompt_tokens_cache",
            },
            "measured_tps_note": _measured_tps_note(backend_name),
        },
        "prefill_tps": _tagged_number(prefill.p50, "tok/s", "banked", source),
        "ttft_ms": _tagged_number(
            ttft.p50,
            "ms",
            _ttft_trust_for_backend(backend_name),
            ttft_source,
        ),
        "decode_tps": _tagged_number(decode.p50, "tok/s", "banked", source),
        "sample_count": _tagged_number(len(samples), "samples", "banked", "backend decode calls"),
        "samples": [_sample_payload(sample, prefill_tag) for sample in samples],
    }


def _error_point(
    backend_name: str,
    level: int,
    context: ContextMeasurement,
    message: str,
    samples: list[BenchSample],
) -> dict[str, Any]:
    prefill_tag = _prefill_tag(backend_name)
    return {
        "ctx_tokens_approx": _tagged_number(
            context.token_value,
            context.token_unit,
            context.token_trust,
            context.token_source,
        ),
        "prompt_word_count": _tagged_number(
            context.prompt_word_count,
            "words",
            "banked",
            "actual split() word count for generated prompt",
        ),
        "status": "error",
        "honesty": {
            "prefill_tag": prefill_tag,
            "projected_warm_note": PROJECTED_WARM_NOTE,
            "warm_cache": {
                "value": PROJECTED_WARM_NOTE,
                "trust": "projected",
                "source": "requires llama-server /slots n_prompt_tokens_cache",
            },
            "measured_tps_note": _measured_tps_note(backend_name),
        },
        "prefill_tps": _tagged_number(None, "tok/s", "suspect", "level failed"),
        "ttft_ms": _tagged_number(None, "ms", "suspect", "level failed"),
        "decode_tps": _tagged_number(None, "tok/s", "suspect", "level failed"),
        "sample_count": _tagged_number(len(samples), "samples", "banked", "completed before error"),
        "samples": [_sample_payload(sample, prefill_tag) for sample in samples],
        "error": {
            "message": message,
            "trust": "banked",
            "source": "backend run_decode",
        },
    }


def _attach_degradation(points: list[dict[str, Any]]) -> None:
    baseline = next((point for point in points if point["status"] == "ok"), None)
    for point in points:
        if point["status"] != "ok" or baseline is None:
            _attach_empty_ratios(point)
            continue
        point["prefill_tps_vs_first"] = _ratio(point, baseline, "prefill_tps")
        point["ttft_ms_vs_first"] = _ratio(point, baseline, "ttft_ms")
        point["decode_tps_vs_first"] = _ratio(point, baseline, "decode_tps")


def _attach_empty_ratios(point: dict[str, Any]) -> None:
    source = "relative to first successful context level"
    point["prefill_tps_vs_first"] = _tagged_number(None, "ratio", "suspect", source)
    point["ttft_ms_vs_first"] = _tagged_number(None, "ratio", "suspect", source)
    point["decode_tps_vs_first"] = _tagged_number(None, "ratio", "suspect", source)


def _ratio(point: dict[str, Any], baseline: dict[str, Any], metric: str) -> dict[str, Any]:
    value = _point_number(point, metric)
    baseline_value = _point_number(baseline, metric)
    ratio: float | int | None
    if value is None or baseline_value is None or baseline_value == 0:
        ratio = None
    else:
        ratio = value / baseline_value
    trust = _combined_trust(point[metric]["trust"], baseline[metric]["trust"])
    return _tagged_number(ratio, "ratio", trust, "relative to first successful context level")


def _measure_context(backend: Backend, model: str, prompt: str) -> ContextMeasurement:
    prompt_word_count = len(prompt.split())
    token_count = _count_prompt_tokens(backend, model, prompt)
    if token_count is not None:
        return ContextMeasurement(
            token_value=token_count,
            token_unit="tokens",
            token_trust="banked",
            token_source=TOKENIZER_CONTEXT_SOURCE,
            prompt_word_count=prompt_word_count,
        )
    return ContextMeasurement(
        token_value=prompt_word_count,
        token_unit=WORD_COUNT_PROXY_UNIT,
        token_trust="projected",
        token_source=WORD_COUNT_SOURCE,
        prompt_word_count=prompt_word_count,
    )


def _count_prompt_tokens(backend: Backend, model: str, prompt: str) -> int | None:
    if backend.name == "mlx":
        return _count_mlx_prompt_tokens(model, prompt)

    counter = getattr(backend, "count_prompt_tokens", None)
    if not callable(counter):
        return None
    try:
        token_count = cast(Callable[[str, str], int], counter)(model, prompt)
        if token_count <= 0:
            return None
    except Exception:
        return None
    return token_count


def _count_mlx_prompt_tokens(model: str, prompt: str) -> int | None:
    model_path = _resolve_mlx_model_path(model)
    if model_path is None:
        return None

    try:
        tokenizer = _load_mlx_tokenizer(model_path)
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            return None
        token_count = len(encode(prompt))
        if token_count <= 0:
            return None
    except Exception:
        return None
    return token_count


def _resolve_mlx_model_path(model: str) -> Path | None:
    try:
        model_path = locate_model(model).path
    except Exception:
        return None
    if not model_path.is_dir():
        return None
    return model_path


def _load_mlx_tokenizer(model_path: Path) -> Any:
    mlx_utils = importlib.import_module("mlx_lm.utils")
    load_tokenizer = getattr(mlx_utils, "load_tokenizer", None)
    if not callable(load_tokenizer):
        raise AttributeError("mlx_lm.utils.load_tokenizer is unavailable")
    return load_tokenizer(model_path)


def _all_context_counts_are_banked(points: list[dict[str, Any]]) -> bool:
    return all(point["ctx_tokens_approx"]["trust"] == "banked" for point in points)


def _all_points_are_fully_banked(points: list[dict[str, Any]]) -> bool:
    return all(_point_is_fully_banked(point) for point in points)


def _point_is_fully_banked(point: dict[str, Any]) -> bool:
    if point["status"] != "ok":
        return False
    tagged_fields = (
        "ctx_tokens_approx",
        "prompt_word_count",
        "prefill_tps",
        "ttft_ms",
        "decode_tps",
        "sample_count",
    )
    if any(point[field]["trust"] != "banked" for field in tagged_fields):
        return False
    samples = point.get("samples")
    if not isinstance(samples, list):
        return False
    return all(_sample_is_fully_banked(sample) for sample in samples)


def _sample_is_fully_banked(sample: Any) -> bool:
    if not isinstance(sample, dict):
        return False
    tagged_fields = ("prefill_tps", "ttft_ms", "decode_tps", "n_predict")
    return all(
        isinstance(sample.get(field), dict) and sample[field].get("trust") == "banked"
        for field in tagged_fields
    )


def _combined_trust(*values: Any) -> Trust:
    if any(value == "suspect" for value in values):
        return "suspect"
    if all(value == "banked" for value in values):
        return "banked"
    return "projected"


def _prompt_seed_for_iteration(backend_name: str, level: int, iteration: int) -> int:
    if backend_name == "mlx":
        return level
    return (level * 1_000_003) + iteration


def _prefill_tag(backend_name: str) -> str:
    if backend_name == "mlx":
        return COLD_PREFILL_TAG
    return SERVER_PREFILL_TAG


def _measured_tps_note(backend_name: str) -> str:
    if backend_name == "mlx":
        return MEASURED_TPS_NOTE
    return SERVER_MEASURED_TPS_NOTE


def _sample_payload(sample: BenchSample, prefill_tag: str) -> dict[str, Any]:
    source = f"backend decode call; {prefill_tag}; varied-word bank"
    backend_name = "mlx" if prefill_tag == COLD_PREFILL_TAG else "server"
    ttft_source = _ttft_source_for_backend(backend_name, source)
    return {
        "prefill_tps": _tagged_number(sample.prefill_tps, "tok/s", "banked", source),
        "ttft_ms": _tagged_number(
            sample.ttft_ms,
            "ms",
            _ttft_trust_for_backend(backend_name),
            ttft_source,
        ),
        "decode_tps": _tagged_number(sample.decode_tps, "tok/s", "banked", source),
        "n_predict": _tagged_number(sample.n_predict, "tokens", "banked", "input"),
    }


def _ttft_trust_for_backend(backend_name: str) -> Trust:
    if backend_name == "mlx":
        return "projected"
    return "banked"


def _ttft_source_for_backend(backend_name: str, source: str) -> str:
    if backend_name == "mlx":
        return f"{MLX_TTFT_SOURCE_NOTE}; {source}"
    return source


def _required_stats(stats: dict[str, MetricStats | None], metric: str) -> MetricStats:
    metric_stats = stats[metric]
    if metric_stats is None:
        raise ValueError(f"required metric has no samples: {metric}")
    return metric_stats


def _point_number(point: dict[str, Any], key: str) -> float | int | None:
    value = point[key]["value"]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value


def _tagged_number(
    value: float | int | None,
    unit: str,
    trust: Trust,
    source: str,
) -> dict[str, Any]:
    return {"value": value, "unit": unit, "trust": trust, "source": source}


def _format_float(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def _format_ratio(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}x"


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|")


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")
    return slug or "model"
