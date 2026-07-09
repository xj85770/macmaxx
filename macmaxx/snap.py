from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, cast

from macmaxx.bench import BenchResult, default_run_dir
from macmaxx.board import BoardResult
from macmaxx.ceiling import CeilingResult
from macmaxx.econ import EconResult
from macmaxx.kvsweep import KVSweepResult
from macmaxx.sstream import SStreamResult
from macmaxx.trust import Trust

CARD_WIDTH = 1200
CARD_SCALE = 2
CARD_BG = "#0D1117"
CARD_BORDER = "#30363D"
ACCENT = "#3FB950"
TEXT_PRIMARY = "#F0F6FC"
TEXT_SECONDARY = "#8B949E"
TEXT_MUTED = "#6E7681"
PILL_TEXT = "#0D1117"
FONT_PATH = "/System/Library/Fonts/SFNSMono.ttf"

TRUST_COLORS: dict[Trust, str] = {
    "banked": "#3FB950",
    "projected": "#D29922",
    "foreign-unverified": "#6E7681",
    "suspect": "#F85149",
    "reference": "#58A6FF",
    "user-supplied": "#8B949E",
}

TRUST_TAGS: tuple[Trust, ...] = (
    "banked",
    "projected",
    "foreign-unverified",
    "suspect",
    "reference",
    "user-supplied",
)

DEFAULT_FOOTER = (
    "trust: banked measured · projected estimate · reference list price · "
    "foreign-unverified import · suspect flagged · macmaxx · local-inference truth on "
    "Apple silicon"
)


class SnapRenderError(RuntimeError):
    pass


@dataclass(frozen=True)
class HeadlineSpec:
    value: str
    label: str
    trust: Trust


@dataclass(frozen=True)
class CardRow:
    label: str
    value: str
    trust: Trust | None = None


@dataclass(frozen=True)
class CardSpec:
    title: str
    subtitle: str
    chip: str
    headline: HeadlineSpec
    rows: list[CardRow]
    footer: str = DEFAULT_FOOTER


@dataclass(frozen=True)
class _Fonts:
    wordmark: Any
    title: Any
    subtitle: Any
    headline: Any
    headline_label: Any
    row: Any
    pill: Any
    footer: Any


def render_card(
    spec: CardSpec,
    run_dir: Path | None = None,
    epoch: int | None = None,
) -> Path:
    image_module, draw_module, font_module = _load_pillow()
    fonts = _load_fonts(font_module)
    scale = CARD_SCALE
    padding = 64
    content_right = CARD_WIDTH - padding

    measure_image = image_module.new("RGB", (scale, scale), CARD_BG)
    measure_draw = draw_module.Draw(measure_image)
    footer_lines = _wrap_text(measure_draw, spec.footer, fonts.footer, CARD_WIDTH - padding * 2)
    subtitle_lines = _wrap_text(
        measure_draw,
        spec.subtitle,
        fonts.subtitle,
        CARD_WIDTH - padding * 2,
        max_lines=2,
    )

    row_count = len(spec.rows)
    row_block = row_count * 48 if row_count else 24
    footer_block = len(footer_lines) * 24
    height = padding * 2 + 96 + 176 + row_block + footer_block + 72

    image = image_module.new("RGB", (CARD_WIDTH * scale, height * scale), CARD_BG)
    draw = draw_module.Draw(image)

    _rounded_rectangle(
        draw,
        (16, 16, CARD_WIDTH - 16, height - 16),
        radius=30,
        outline=CARD_BORDER,
        width=1,
    )

    y = padding
    _draw_text(draw, (padding, y), "macmaxx", fonts.wordmark, ACCENT)
    _draw_chip(draw, spec.chip, fonts.pill, content_right, y - 3)
    y += 40
    _draw_text(draw, (padding, y), _display_title(spec.title), fonts.title, TEXT_SECONDARY)
    y += 33
    for line in subtitle_lines:
        _draw_text(draw, (padding, y), line, fonts.subtitle, TEXT_MUTED)
        y += 27

    y += 48
    headline_pill = _pill_size(draw, spec.headline.trust, fonts.pill, x_padding=16, height=34)
    headline_max_width = content_right - padding - headline_pill[0] - 28
    headline_value = _fit_text(draw, spec.headline.value, fonts.headline, headline_max_width)
    _draw_text(draw, (padding, y), headline_value, fonts.headline, TEXT_PRIMARY)
    headline_width = _text_width(draw, headline_value, fonts.headline)
    _draw_pill(
        draw,
        spec.headline.trust,
        fonts.pill,
        padding + headline_width + 24,
        y + 24,
        x_padding=16,
        height=34,
    )
    y += 88
    label = _fit_text(
        draw,
        spec.headline.label,
        fonts.headline_label,
        CARD_WIDTH - padding * 2,
    )
    _draw_text(draw, (padding, y), label, fonts.headline_label, TEXT_SECONDARY)

    y += 58
    _line(draw, padding, y, content_right, CARD_BORDER)
    y += 28
    for row in spec.rows:
        _draw_row(draw, row, fonts, padding, content_right, y)
        y += 48

    y += 18
    _line(draw, padding, y, content_right, CARD_BORDER)
    y += 28
    for line in footer_lines:
        _draw_text(draw, (padding, y), line, fonts.footer, TEXT_MUTED)
        y += 24

    resolved_run_dir = default_run_dir() if run_dir is None else run_dir
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    resolved_epoch = int(time.time()) if epoch is None else epoch
    path = resolved_run_dir / f"snap-{_command_slug(spec.title)}-{resolved_epoch}.png"
    try:
        image.save(path)
    except OSError as exc:
        raise SnapRenderError(f"could not write snap PNG: {exc}") from exc
    return path


def bench_card_spec(result: BenchResult) -> CardSpec:
    payload = result.payload
    metrics = _dict_payload(payload.get("metrics"))
    model = str(payload.get("model", "unknown model"))
    backend = str(payload.get("backend", "unknown backend"))
    decode = _metric_p50(metrics, "decode_tps")
    ttft = _metric_p50(metrics, "ttft_ms")
    prefill = _metric_p50(metrics, "prefill_tps")
    peak_mem = _metric_p50(metrics, "peak_wired_mem_gb")
    energy = _metric_p50(metrics, "energy_j_per_token")
    rows = [
        CardRow("TTFT p50", _format_tagged(ttft), _trust_of_tagged(ttft)),
        CardRow("prefill p50", _format_tagged(prefill), _trust_of_tagged(prefill)),
        CardRow("peak wired mem", _format_tagged(peak_mem), _trust_of_tagged(peak_mem)),
        CardRow("energy/token", _format_tagged(energy), _trust_of_tagged(energy)),
    ]
    return CardSpec(
        title="macmaxx · bench",
        subtitle=f"{_short_model(model)} · {backend}",
        chip=_chip_label(payload.get("box")),
        headline=HeadlineSpec(
            value=_format_tagged(decode),
            label=f"decode · {_short_model(model)}",
            trust=_trust_of_tagged(decode),
        ),
        rows=rows,
    )


def board_card_spec(result: BoardResult) -> CardSpec:
    rows = sorted(result.rows, key=lambda row: row.decode_tps, reverse=True)
    if not rows:
        return CardSpec(
            title="macmaxx · board",
            subtitle="leaderboard scan",
            chip=_chip_label("Apple silicon"),
            headline=HeadlineSpec("no entries", "leaderboard scan found no results", "suspect"),
            rows=[
                CardRow("output", str(result.output_path), None),
                CardRow("skipped foreign JSON", str(result.skipped_foreign), None),
            ],
        )

    leader = rows[0]
    card_rows = [
        CardRow(
            f"#{index} {_short_model(row.model)}",
            f"{_format_number(row.decode_tps)} tok/s · {row.backend}",
            row.trust,
        )
        for index, row in enumerate(rows[1:6], start=2)
    ]
    card_rows.append(CardRow("skipped foreign JSON", str(result.skipped_foreign), None))
    return CardSpec(
        title="macmaxx · board",
        subtitle="leaderboard · best decode per model/backend/box",
        chip=_chip_label(leader.box),
        headline=HeadlineSpec(
            value=f"{_format_number(leader.decode_tps)} tok/s",
            label=f"#1 {_short_model(leader.model)} · {leader.backend} · {leader.quant}",
            trust=leader.trust,
        ),
        rows=card_rows,
    )


def ceiling_card_spec(result: CeilingResult) -> CardSpec:
    ceiling = result.ceiling_tps
    rows = [
        CardRow("measured decode", "-", None),
        CardRow("ceiling", _format_number_with_unit(ceiling.value, ceiling.unit), ceiling.trust),
        CardRow(
            "bandwidth",
            _format_number_with_unit(result.bandwidth_gbps.value, result.bandwidth_gbps.unit),
            result.bandwidth_gbps.trust,
        ),
    ]
    if result.comparison is not None:
        comparison = result.comparison
        rows[0] = CardRow(
            "measured decode",
            f"{_format_number(comparison.measured_tps)} tok/s",
            "banked",
        )
        headline = HeadlineSpec(
            value=f"{_format_number(comparison.percent_of_ceiling)}%",
            label="measured decode vs physics ceiling",
            trust=ceiling.trust,
        )
    else:
        headline = HeadlineSpec(
            value=_format_number_with_unit(ceiling.value, ceiling.unit),
            label="physics-floor decode ceiling",
            trust=ceiling.trust,
        )
    rows.append(
        CardRow(
            "active weights",
            _format_number_with_unit(
                result.model_read.active_gb.value,
                result.model_read.active_gb.unit,
            ),
            result.model_read.active_gb.trust,
        )
    )
    return CardSpec(
        title="macmaxx · ceiling",
        subtitle=f"{_short_model(result.model_read.model)} · {result.model_read.backend}",
        chip=_chip_label("Apple silicon"),
        headline=headline,
        rows=rows,
    )


def sstream_card_spec(result: SStreamResult) -> CardSpec:
    streamed_trust: Trust = "projected"
    rows = [
        CardRow(
            "NVMe bandwidth",
            "-"
            if result.nvme_bw is None
            else _format_number_with_unit(result.nvme_bw.value, result.nvme_bw.unit),
            None if result.nvme_bw is None else result.nvme_bw.trust,
        ),
        CardRow(
            "streamed GB/token",
            f"{_format_number(result.streaming_model.streamed_gb_per_token)} GB/token",
            streamed_trust,
        ),
        CardRow(
            "RAM budget",
            _format_number_with_unit(result.ram_budget_gb.value, result.ram_budget_gb.unit),
            result.ram_budget_gb.trust,
        ),
    ]
    if result.stream_ceiling_tps is None:
        headline = HeadlineSpec(
            value="fits in RAM",
            label="not disk-bound; SSD streaming ceiling not needed",
            trust=result.ram_budget_gb.trust,
        )
    else:
        headline = HeadlineSpec(
            value=_format_number_with_unit(
                result.stream_ceiling_tps.value,
                result.stream_ceiling_tps.unit,
            ),
            label=f"stream ceiling · {_short_model(result.model_read.model)}",
            trust=result.stream_ceiling_tps.trust,
        )
    return CardSpec(
        title="macmaxx · sstream",
        subtitle=f"{_short_model(result.model_read.model)} · {result.model_read.backend}",
        chip=_chip_label("Apple silicon"),
        headline=headline,
        rows=rows,
    )


def econ_card_spec(result: EconResult) -> CardSpec:
    payload = result.to_dict()
    local = _dict_payload(_dict_payload(payload.get("local")).get("usd_per_1m_output_tokens"))
    cloud_rows = []
    for cloud in _list_payload(payload.get("cloud"))[:5]:
        if not isinstance(cloud, dict):
            continue
        price = _dict_payload(cloud.get("usd_per_1m_output_tokens"))
        ratio = _dict_payload(cloud.get("local_is_x_cheaper"))
        name = str(cloud.get("model", "cloud reference"))
        cloud_rows.append(
            CardRow(
                _short_cloud_name(name),
                f"{_format_money(price)} · {_format_number(_coerce_float(ratio.get('value')))}x",
                _trust_of_tagged(price),
            )
        )
    cloud_rows.append(
        CardRow(
            "bench decode",
            f"{_format_number(result.bench.decode_tps_p50)} tok/s",
            "banked",
        )
    )
    return CardSpec(
        title="macmaxx · econ",
        subtitle=f"{_short_model(result.model)} · {result.backend}",
        chip=_chip_label("Apple silicon"),
        headline=HeadlineSpec(
            value=_format_money(local),
            label="local energy cost per 1M output tokens",
            trust=_trust_of_tagged(local),
        ),
        rows=cloud_rows,
    )


def kv_sweep_card_spec(result: KVSweepResult) -> CardSpec:
    payload = result.payload
    points = [point for point in _list_payload(payload.get("points")) if isinstance(point, dict)]
    sorted_points = sorted(
        points,
        key=lambda point: _tagged_float(point.get("ctx_tokens_approx")) or -1,
    )
    largest = sorted_points[-1] if sorted_points else {}
    largest_ctx = _dict_payload(largest.get("ctx_tokens_approx"))
    largest_decode = _dict_payload(largest.get("decode_tps"))
    rows = []
    for point in sorted_points:
        ctx = _dict_payload(point.get("ctx_tokens_approx"))
        decode = _dict_payload(point.get("decode_tps"))
        ttft = _dict_payload(point.get("ttft_ms"))
        rows.append(
            CardRow(
                f"ctx {_format_number(_coerce_float(ctx.get('value')))}",
                f"{_format_tagged(decode)} · TTFT {_format_tagged(ttft)}",
                _trust_of_tagged(decode),
            )
        )
    if not rows:
        rows.append(CardRow("points", "no sweep points", "suspect"))
    model = str(payload.get("model", "unknown model"))
    backend = str(payload.get("backend", "unknown backend"))
    return CardSpec(
        title="macmaxx · kv-sweep",
        subtitle=f"{_short_model(model)} · {backend}",
        chip=_chip_label("Apple silicon"),
        headline=HeadlineSpec(
            value=_format_tagged(largest_decode),
            label=f"decode @ {_format_tagged(largest_ctx)} context",
            trust=_trust_of_tagged(largest_decode),
        ),
        rows=rows,
    )


def _load_pillow() -> tuple[Any, Any, Any]:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        raise SnapRenderError(f"Pillow is required for --snap: {exc}") from exc
    return Image, ImageDraw, ImageFont


def _load_fonts(font_module: Any) -> _Fonts:
    def load(size: int) -> Any:
        scaled_size = size * CARD_SCALE
        try:
            return font_module.truetype(FONT_PATH, scaled_size)
        except OSError:
            try:
                return font_module.truetype("DejaVuSansMono.ttf", scaled_size)
            except OSError:
                try:
                    return font_module.load_default(size=scaled_size)
                except TypeError:
                    return font_module.load_default()

    return _Fonts(
        wordmark=load(24),
        title=load(26),
        subtitle=load(21),
        headline=load(72),
        headline_label=load(24),
        row=load(26),
        pill=load(18),
        footer=load(17),
    )


def _draw_row(draw: Any, row: CardRow, fonts: _Fonts, left: int, right: int, y: int) -> None:
    pill_width = 0
    if row.trust is not None:
        pill_width, _ = _pill_size(draw, row.trust, fonts.pill, x_padding=11, height=28)
    label_width = 435
    value_right = right - pill_width - (16 if row.trust is not None else 0)
    value_max = value_right - left - label_width - 28
    label = _fit_text(draw, row.label, fonts.row, label_width)
    value = _fit_text(draw, row.value, fonts.row, max(120, value_max))
    _draw_text(draw, (left, y), label, fonts.row, TEXT_MUTED)
    value_width = _text_width(draw, value, fonts.row)
    _draw_text(draw, (value_right - value_width, y), value, fonts.row, TEXT_PRIMARY)
    if row.trust is not None:
        _draw_pill(draw, row.trust, fonts.pill, right - pill_width, y + 2, 11, 28)


def _draw_chip(draw: Any, chip: str, font: Any, right: int, y: int) -> None:
    text = _fit_text(draw, chip, font, 430)
    width = _text_width(draw, text, font) + 28
    _rounded_rectangle(
        draw,
        (right - width, y, right, y + 31),
        radius=15,
        fill=None,
        outline=CARD_BORDER,
        width=1,
    )
    _draw_text(draw, (right - width + 14, y + 6), text, font, TEXT_SECONDARY)


def _draw_pill(
    draw: Any,
    trust: Trust,
    font: Any,
    x: int,
    y: int,
    x_padding: int,
    height: int,
) -> None:
    width, _ = _pill_size(draw, trust, font, x_padding, height)
    _rounded_rectangle(
        draw,
        (x, y, x + width, y + height),
        radius=height // 2,
        fill=TRUST_COLORS[trust],
    )
    _draw_text(draw, (x + x_padding, y + 6), trust, font, PILL_TEXT)


def _pill_size(
    draw: Any,
    trust: Trust,
    font: Any,
    x_padding: int,
    height: int,
) -> tuple[int, int]:
    return _text_width(draw, trust, font) + x_padding * 2, height


def _draw_text(draw: Any, xy: tuple[int, int], text: str, font: Any, fill: str) -> None:
    draw.text((_scale(xy[0]), _scale(xy[1])), text, font=font, fill=fill)


def _rounded_rectangle(
    draw: Any,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: str | None = None,
    outline: str | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(
        tuple(_scale(value) for value in xy),
        radius=_scale(radius),
        fill=fill,
        outline=outline,
        width=_scale(width),
    )


def _line(draw: Any, left: int, y: int, right: int, fill: str) -> None:
    draw.line((_scale(left), _scale(y), _scale(right), _scale(y)), fill=fill, width=_scale(1))


def _text_width(draw: Any, text: str, font: Any) -> int:
    bbox = draw.textbbox((_scale(0), _scale(0)), text, font=font)
    width = float(bbox[2] - bbox[0])
    return int(math.ceil(width / CARD_SCALE))


def _fit_text(draw: Any, text: str, font: Any, max_width: int) -> str:
    if _text_width(draw, text, font) <= max_width:
        return text
    suffix = "..."
    low = 0
    high = max(0, len(text))
    best = suffix
    while low <= high:
        mid = (low + high) // 2
        candidate = text[:mid].rstrip() + suffix
        if _text_width(draw, candidate, font) <= max_width:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def _wrap_text(
    draw: Any,
    text: str,
    font: Any,
    max_width: int,
    max_lines: int | None = None,
) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
            continue
        lines.append(_fit_text(draw, current, font, max_width))
        current = word
        if max_lines is not None and len(lines) >= max_lines:
            lines[-1] = _fit_text(draw, f"{lines[-1]} ...", font, max_width)
            return lines
    lines.append(_fit_text(draw, current, font, max_width))
    if max_lines is not None and len(lines) > max_lines:
        clipped = lines[:max_lines]
        clipped[-1] = _fit_text(draw, f"{clipped[-1]} ...", font, max_width)
        return clipped
    return lines


def _scale(value: int) -> int:
    return value * CARD_SCALE


def _command_slug(title: str) -> str:
    tail = title.rsplit("·", maxsplit=1)[-1].strip()
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", tail).strip("-").lower()
    return slug or "card"


def _display_title(title: str) -> str:
    if "·" in title:
        return title.rsplit("·", maxsplit=1)[-1].strip()
    return title


def _chip_label(value: object) -> str:
    text = str(value) if value not in (None, "") else "Apple silicon"
    # Prefer the marketing chip name (e.g. "Apple M5 Max") over the full box
    # string ("MacBook Pro (Mac17,6) / Apple M5 Max") so the chip never ellipsizes.
    if "/" in text:
        text = text.rsplit("/", maxsplit=1)[-1].strip()
    return f"{text} · {date.today().isoformat()}"


def _metric_p50(metrics: dict[str, Any], metric: str) -> dict[str, Any]:
    metric_payload = _dict_payload(metrics.get(metric))
    p50 = metric_payload.get("p50")
    if isinstance(p50, dict):
        return cast(dict[str, Any], p50)
    return {
        "value": _coerce_float(p50),
        "unit": str(metric_payload.get("unit", "")),
        "trust": _normalize_trust(metric_payload.get("trust")),
        "source": str(metric_payload.get("source", "")),
    }


def _format_tagged(payload: dict[str, Any]) -> str:
    value = _coerce_float(payload.get("value"))
    unit = str(payload.get("unit", "") or "")
    if value is None:
        return "-"
    return _format_number_with_unit(value, unit)


def _format_number_with_unit(value: float, unit: str) -> str:
    compact_unit = unit.replace("tokens/second", "tok/s").replace("J/token", "J/tok")
    return f"{_format_number(value)} {compact_unit}".strip()


def _format_money(payload: dict[str, Any]) -> str:
    value = _coerce_float(payload.get("value"))
    if value is None:
        return "-"
    return f"${_format_number(value)}/1M"


def _format_number(value: float | None) -> str:
    if value is None:
        return "-"
    absolute = abs(value)
    if absolute >= 100:
        return f"{value:,.0f}"
    if absolute >= 10:
        return f"{value:,.1f}"
    if absolute >= 1:
        return f"{value:,.2f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _trust_of_tagged(payload: dict[str, Any]) -> Trust:
    return _normalize_trust(payload.get("trust"))


def _normalize_trust(value: object) -> Trust:
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in TRUST_COLORS:
            return cast(Trust, lowered)
        if lowered in {"foreign_unverified", "foreign", "unverified"}:
            return "foreign-unverified"
    return "suspect"


def _tagged_float(value: object) -> float | None:
    return _coerce_float(_dict_payload(value).get("value"))


def _coerce_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict):
        return _coerce_float(value.get("value"))
    return None


def _dict_payload(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _list_payload(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _short_model(value: str) -> str:
    cleaned = value.rstrip("/")
    if "/" in cleaned:
        return cleaned.rsplit("/", maxsplit=1)[-1] or cleaned
    return cleaned


def _short_cloud_name(value: str) -> str:
    return value.replace(" (placeholder list price)", "").replace(" output", "")
