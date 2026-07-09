from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from macmaxx.bench import runs_root
from macmaxx.trust import Trust

LOCAL_COST_SOURCE_TEMPLATE = (
    "projected (energy assumption power_w={power_w:g} / gate: sudo powermetrics)"
)
KWH_COST_SOURCE = "assumed electricity price; user-editable, not measured by macmaxx"
CLOUD_RATE_SOURCE = (
    "REFERENCE ONLY: published list price as-of 2026-07 \u2014 VERIFY, not measured"
)

# User-editable reference OUTPUT token prices, in USD per 1M output tokens.
# These are placeholder-labeled list-price entries; verify and edit before relying on them.
CLOUD_RATE_CARD: dict[str, float] = {
    "openai/gpt-4.1-mini output (placeholder list price)": 1.60,
    "anthropic/claude-sonnet output (placeholder list price)": 15.00,
    "google/gemini-pro output (placeholder list price)": 10.00,
}


class EconError(RuntimeError):
    pass


class EconNoBenchError(EconError):
    pass


@dataclass(frozen=True)
class BenchReference:
    path: Path
    decode_tps_p50: float


@dataclass(frozen=True)
class EconResult:
    model: str
    backend: str
    bench: BenchReference
    power_w: float
    kwh_cost: float
    energy_j_per_token: float
    kwh_per_1m_output_tokens: float
    local_usd_per_1m_output_tokens: float
    cloud_rates: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        local_source = _local_cost_source(self.power_w)
        local_cost = _tagged_number(
            self.local_usd_per_1m_output_tokens,
            "USD/1M output tokens",
            "projected",
            local_source,
        )
        return {
            "schema": "macmaxx.econ.v1",
            "model": self.model,
            "backend": self.backend,
            "bench": {
                "path": str(self.bench.path),
                "decode_tps_p50": _tagged_number(
                    self.bench.decode_tps_p50,
                    "tok/s",
                    "banked",
                    "latest matching macmaxx bench p50 decode",
                ),
            },
            "assumptions": {
                "power_w": _tagged_number(
                    self.power_w,
                    "W",
                    "projected",
                    local_source,
                ),
                "kwh_cost": _tagged_number(
                    self.kwh_cost,
                    "USD/kWh",
                    "projected",
                    KWH_COST_SOURCE,
                ),
            },
            "local": {
                "energy_j_per_token": _tagged_number(
                    self.energy_j_per_token,
                    "J/token",
                    "projected",
                    local_source,
                ),
                "kwh_per_1m_output_tokens": _tagged_number(
                    self.kwh_per_1m_output_tokens,
                    "kWh/1M output tokens",
                    "projected",
                    local_source,
                ),
                "usd_per_1m_output_tokens": local_cost,
            },
            "cloud": [
                {
                    "model": name,
                    "usd_per_1m_output_tokens": _tagged_number(
                        rate,
                        "USD/1M output tokens",
                        "reference",
                        CLOUD_RATE_SOURCE,
                    ),
                    "local_is_x_cheaper": _tagged_number(
                        rate / self.local_usd_per_1m_output_tokens,
                        "x",
                        "projected",
                        (
                            "energy-only local cost (no hardware amortization/idle power) vs "
                            "UNVERIFIED cloud list price"
                        ),
                    ),
                }
                for name, rate in self.cloud_rates.items()
            ],
        }


def run_econ(
    model: str,
    backend: str = "mlx",
    power_w: float = 45.0,
    kwh_cost: float = 0.20,
    scan_root: Path | None = None,
    cloud_rates: dict[str, float] | None = None,
) -> EconResult:
    if power_w <= 0:
        raise EconError("power_w must be greater than 0")
    if kwh_cost <= 0:
        raise EconError("kwh_cost must be greater than 0")

    bench = find_latest_bench(model, backend, scan_root=scan_root)
    if bench is None:
        raise EconNoBenchError(
            f"no bench found \u2014 run "
            f"`macmaxx bench --model {model} --backend {backend}` first"
        )

    rates = dict(CLOUD_RATE_CARD if cloud_rates is None else cloud_rates)
    for name, rate in rates.items():
        if rate <= 0:
            raise EconError(f"cloud rate for {name!r} must be greater than 0")

    energy_j_per_token = power_w / bench.decode_tps_p50
    kwh_per_1m_output_tokens = energy_j_per_token * 1_000_000 / 3_600_000
    local_usd_per_1m_output_tokens = kwh_per_1m_output_tokens * kwh_cost
    return EconResult(
        model=model,
        backend=backend,
        bench=bench,
        power_w=power_w,
        kwh_cost=kwh_cost,
        energy_j_per_token=energy_j_per_token,
        kwh_per_1m_output_tokens=kwh_per_1m_output_tokens,
        local_usd_per_1m_output_tokens=local_usd_per_1m_output_tokens,
        cloud_rates=rates,
    )


def find_latest_bench(
    model: str,
    backend: str,
    scan_root: Path | None = None,
) -> BenchReference | None:
    root = runs_root() if scan_root is None else scan_root
    if not root.exists():
        return None

    candidates: list[tuple[float, Path, float]] = []
    for path in sorted(root.glob("**/*.json")):
        data = _load_json_object(path)
        if data is None or data.get("schema") != "macmaxx.bench.v1":
            continue
        if data.get("model") != model or data.get("backend") != backend:
            continue
        decode_tps = _decode_tps_p50(data)
        if decode_tps is None or decode_tps <= 0:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, path, decode_tps))

    if not candidates:
        return None
    _, path, decode_tps = max(candidates, key=lambda item: item[0])
    return BenchReference(path=path, decode_tps_p50=decode_tps)


def print_econ_human(result: EconResult) -> str:
    payload = result.to_dict()
    local = payload["local"]["usd_per_1m_output_tokens"]
    power = payload["assumptions"]["power_w"]
    kwh = payload["assumptions"]["kwh_cost"]
    decode = payload["bench"]["decode_tps_p50"]
    lines = [
        f"macmaxx econ: model={result.model} backend={result.backend}",
        f"bench: {result.bench.path}",
        f"decode_tps_p50: {_format_tagged(decode)}",
        f"assumed_power_w: {_format_tagged(power)}",
        f"kwh_cost: {_format_tagged(kwh)}",
        f"local_usd_per_1m_output_tokens: {_format_money(local)}",
        "cloud_reference_rates:",
    ]
    for row in payload["cloud"]:
        cloud_cost = row["usd_per_1m_output_tokens"]
        ratio = row["local_is_x_cheaper"]
        lines.append(
            f"- {row['model']}: {_format_money(cloud_cost)}; "
            f"local is {_format_value(ratio['value'])}x cheaper than {row['model']} "
            f"[{ratio['trust']}/{ratio['source']}]"
        )
    return "\n".join(lines)


def _load_json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _decode_tps_p50(data: dict[str, Any]) -> float | None:
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        return None
    decode_tps = metrics.get("decode_tps")
    if not isinstance(decode_tps, dict):
        return _coerce_float(decode_tps)
    p50 = decode_tps.get("p50")
    if isinstance(p50, dict):
        return _coerce_float(p50.get("value"))
    return _coerce_float(p50)


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict):
        return _coerce_float(value.get("value"))
    return None


def _tagged_number(value: float | int, unit: str, trust: Trust, source: str) -> dict[str, Any]:
    return {"value": value, "unit": unit, "trust": trust, "source": source}


def _local_cost_source(power_w: float) -> str:
    return LOCAL_COST_SOURCE_TEMPLATE.format(power_w=power_w)


def _format_tagged(payload: dict[str, Any]) -> str:
    return (
        f"{_format_value(payload['value'])} {payload['unit']} "
        f"[{payload['trust']}/{payload['source']}]"
    )


def _format_money(payload: dict[str, Any]) -> str:
    return (
        f"${_format_value(payload['value'])}/1M output tokens "
        f"[{payload['trust']}/{payload['source']}]"
    )


def _format_value(value: Any) -> str:
    if isinstance(value, int | float):
        return f"{value:.4f}"
    return "-"
