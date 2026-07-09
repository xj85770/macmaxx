from pathlib import Path

from macmaxx.bench import BenchResult
from macmaxx.snap import (
    TRUST_COLORS,
    TRUST_TAGS,
    CardRow,
    CardSpec,
    HeadlineSpec,
    bench_card_spec,
    render_card,
)


def test_render_card_writes_nontrivial_png(tmp_path: Path) -> None:
    spec = CardSpec(
        title="macmaxx · bench",
        subtitle="Qwen3-0.6B-4bit · mlx",
        chip="Apple Test · 2026-07-09",
        headline=HeadlineSpec("631 tok/s", "decode · Qwen3-0.6B-4bit", "banked"),
        rows=[
            CardRow("TTFT p50", "10.2 ms", "projected"),
            CardRow("prefill p50", "4,200 tok/s", "banked"),
            CardRow("peak wired mem", "2.30 GB", "banked"),
            CardRow("energy/token", "0.071 J/tok", "projected"),
        ],
        footer=(
            "trust: banked measured · projected estimate · macmaxx · "
            "local-inference truth on Apple silicon"
        ),
    )

    path = render_card(spec, run_dir=tmp_path, epoch=123)

    assert path == tmp_path / "snap-bench-123.png"
    assert path.exists()
    assert path.stat().st_size > 3_000


def test_trust_color_map_covers_all_tags() -> None:
    assert set(TRUST_COLORS) == set(TRUST_TAGS)


def test_bench_adapter_preserves_headline_trust(tmp_path: Path) -> None:
    result = BenchResult(
        path=tmp_path / "bench.json",
        payload={
            "model": "mock-4bit",
            "backend": "mlx",
            "box": "Apple Test",
            "metrics": {
                "decode_tps": {"p50": _tagged(123.0, "tok/s", "suspect")},
                "ttft_ms": {"p50": _tagged(10.0, "ms", "projected")},
                "prefill_tps": {"p50": _tagged(999.0, "tok/s", "banked")},
                "peak_wired_mem_gb": {"p50": _tagged(2.0, "GB", "banked")},
                "energy_j_per_token": {"p50": _tagged(0.5, "J/token", "projected")},
            },
        },
    )

    spec = bench_card_spec(result)

    assert spec.headline.trust == "suspect"


def _tagged(value: float, unit: str, trust: str) -> dict[str, object]:
    return {"value": value, "unit": unit, "trust": trust, "source": "test"}
