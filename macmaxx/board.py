from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from macmaxx.bench import default_run_dir, infer_quant, runs_root
from macmaxx.trust import Trust

_DENIED_JSON_FILENAMES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "added_tokens.json",
}
_MAX_FOREIGN_FIELD_LEN = 200


@dataclass(frozen=True)
class LeaderboardRow:
    model: str
    backend: str
    quant: str
    box: str
    decode_tps: float
    ttft_ms: float | None
    prefill_tps: float | None
    peak_wired_mem_gb: float | None
    energy_j_per_token: float | None
    energy_trust: Trust
    trust: Trust
    source: str


@dataclass(frozen=True)
class BoardResult:
    rows: list[LeaderboardRow]
    skipped_foreign: int
    output_path: Path
    markdown: str


def build_leaderboard(
    scan_root: Path | None = None,
    output_path: Path | None = None,
) -> BoardResult:
    rows: list[LeaderboardRow] = []
    skipped_foreign = 0
    resolved_scan_root = runs_root() if scan_root is None else scan_root
    resolved_output_path = (
        default_run_dir() / "leaderboard.md" if output_path is None else output_path
    )

    json_paths = sorted(resolved_scan_root.glob("**/*.json")) if resolved_scan_root.exists() else []

    for path in json_paths:
        if _is_denied_json_filename(path):
            skipped_foreign += 1
            continue
        data = _load_json_object(path)
        if data is None:
            skipped_foreign += 1
            continue
        row = _row_from_macmaxx(data, path)
        if row is None:
            row = _row_from_foreign(data, path)
        if row is None:
            skipped_foreign += 1
            continue
        rows.append(row)

    grouped = _best_rows(rows)
    markdown = render_markdown(grouped, skipped_foreign)
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_output_path.write_text(markdown + "\n")
    return BoardResult(
        rows=grouped,
        skipped_foreign=skipped_foreign,
        output_path=resolved_output_path,
        markdown=markdown,
    )


def render_markdown(rows: list[LeaderboardRow], skipped_foreign: int) -> str:
    sorted_rows = sorted(rows, key=lambda row: row.decode_tps, reverse=True)
    lines = [
        "# macmaxx leaderboard",
        "",
        "| rank | model | backend | quant | box | decode tok/s | TTFT ms | "
        "prefill tok/s | peak wired GB | energy/tok | $/1M tok | trust | source |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for index, row in enumerate(sorted_rows, start=1):
        trust = _normalize_trust(row.trust)
        lines.append(
            "| "
            f"{index} [{trust}] | "
            f"{_escape(row.model)} | "
            f"{_escape(row.backend)} | "
            f"{_escape(row.quant)} | "
            f"{_escape(row.box)} | "
            f"{row.decode_tps:.4f} [{trust}] | "
            f"{_fmt_optional(row.ttft_ms, trust)} | "
            f"{_fmt_optional(row.prefill_tps, trust)} | "
            f"{_fmt_optional(row.peak_wired_mem_gb, trust)} | "
            f"{_fmt_optional(row.energy_j_per_token, row.energy_trust)} | "
            "- | "
            f"{trust} | "
            f"{_escape(row.source)} |"
        )
    lines.extend(
        [
            "",
            "Legend: banked = measured macmaxx result; foreign-unverified = imported "
            "unverified result; projected = estimate.",
            "",
            f"Skipped foreign_json_without_tps: {skipped_foreign} [banked scan]",
        ]
    )
    return "\n".join(lines)


def _load_json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _is_denied_json_filename(path: Path) -> bool:
    name = path.name
    return (
        name in _DENIED_JSON_FILENAMES
        or name.endswith(".index.json")
        or name.endswith(".safetensors.index.json")
    )


def _row_from_macmaxx(data: dict[str, Any], path: Path) -> LeaderboardRow | None:
    if data.get("schema") != "macmaxx.bench.v1":
        return None
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        return None
    decode_tps = _metric_p50(metrics.get("decode_tps"))
    if decode_tps is None:
        return None
    model = str(data.get("model", path.stem))
    backend = str(data.get("backend", "unknown"))
    quant = str(data.get("quant") or infer_quant(model))
    box = str(data.get("box", "unknown"))
    trust = _macmaxx_trust_for_path(path)
    energy = _metric_p50_with_trust(metrics.get("energy_j_per_token"))
    return LeaderboardRow(
        model=model,
        backend=backend,
        quant=quant,
        box=box,
        decode_tps=decode_tps,
        ttft_ms=_metric_p50(metrics.get("ttft_ms")),
        prefill_tps=_metric_p50(metrics.get("prefill_tps")),
        peak_wired_mem_gb=_metric_p50(metrics.get("peak_wired_mem_gb")),
        energy_j_per_token=energy[0],
        energy_trust=energy[1] or "projected",
        trust=trust,
        source=str(path),
    )


def _row_from_foreign(data: dict[str, Any], path: Path) -> LeaderboardRow | None:
    decode_tps = _first_number(
        data,
        ("decode_tps", "tokens_per_second", "tokens_per_sec", "tok_per_sec", "tps"),
    )
    if decode_tps is None:
        return None
    model = _first_clean_scalar(data, ("model", "model_name"), path.stem)
    if model is None:
        return None
    backend = _first_clean_scalar(data, ("backend", "engine"), "foreign")
    quant = _first_clean_scalar(data, ("quant",), infer_quant(model))
    box = _first_clean_scalar(data, ("box", "host"), "unknown")
    return LeaderboardRow(
        model=model,
        backend=backend or "foreign",
        quant=quant or infer_quant(model),
        box=box or "unknown",
        decode_tps=decode_tps,
        ttft_ms=_first_number(data, ("ttft_ms", "time_to_first_token_ms")),
        prefill_tps=_first_number(data, ("prefill_tps", "prompt_tps")),
        peak_wired_mem_gb=_first_number(data, ("peak_wired_mem_gb", "peak_mem_gb")),
        energy_j_per_token=None,
        energy_trust="projected",
        trust="foreign-unverified",
        source=str(path),
    )


def _best_rows(rows: list[LeaderboardRow]) -> list[LeaderboardRow]:
    by_key: dict[tuple[str, str, str, str], LeaderboardRow] = {}
    for row in rows:
        key = (row.model, row.backend, row.quant, row.box)
        current = by_key.get(key)
        if current is None or row.decode_tps > current.decode_tps:
            by_key[key] = row
    return list(by_key.values())


def _macmaxx_trust_for_path(path: Path) -> Trust:
    output_dir = (runs_root() / "macmaxx").resolve()
    try:
        resolved_path = path.resolve()
    except OSError:
        return "foreign-unverified"
    if resolved_path.is_relative_to(output_dir):
        return "banked"
    return "foreign-unverified"


def _metric_p50(value: Any) -> float | None:
    if isinstance(value, dict):
        p50 = value.get("p50")
        if isinstance(p50, dict):
            return _coerce_float(p50.get("value"))
        return _coerce_float(p50)
    return _coerce_float(value)


def _metric_p50_with_trust(value: Any) -> tuple[float | None, Trust | None]:
    if isinstance(value, dict):
        p50 = value.get("p50")
        if isinstance(p50, dict):
            trust = p50.get("trust")
            return (
                _coerce_float(p50.get("value")),
                _normalize_trust(trust) if isinstance(trust, str) else None,
            )
        return _coerce_float(p50), None
    return _coerce_float(value), None


def _first_number(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in data:
            number = _coerce_float(data[key])
            if number is not None:
                return number
    return None


def _first_clean_scalar(
    data: dict[str, Any], keys: tuple[str, ...], fallback: str | int | float
) -> str | None:
    for key in keys:
        value = data.get(key)
        if value is None or value == "":
            continue
        return _clean_scalar_text(value)
    return _clean_scalar_text(fallback)


def _clean_scalar_text(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    text = str(value)
    if len(text) > _MAX_FOREIGN_FIELD_LEN:
        return None
    return text


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict):
        return _coerce_float(value.get("value"))
    return None


def _fmt_optional(value: float | None, trust: Trust) -> str:
    if value is None:
        return "-"
    return f"{value:.4f} [{trust}]"


def _normalize_trust(value: str) -> Trust:
    lowered = value.lower()
    if lowered in {
        "banked",
        "projected",
        "foreign-unverified",
        "reference",
        "user-supplied",
        "suspect",
    }:
        return cast(Trust, lowered)
    if lowered in {"foreign_unverified", "unverified", "foreign"}:
        return "foreign-unverified"
    return "foreign-unverified"


def _escape(value: str) -> str:
    return value.replace("|", "\\|")
