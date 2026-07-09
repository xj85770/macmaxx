import json
import os
from pathlib import Path

import pytest

from macmaxx import cli, econ
from macmaxx.econ import find_latest_bench, run_econ


def test_run_econ_uses_latest_matching_bench_and_tags_costs(tmp_path: Path) -> None:
    older = tmp_path / "older.json"
    newer = tmp_path / "newer.json"
    _write_bench(older, model="model-a", backend="mlx", decode_tps=10.0)
    _write_bench(newer, model="model-a", backend="mlx", decode_tps=20.0)
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_700_000_100, 1_700_000_100))

    result = run_econ(
        "model-a",
        backend="mlx",
        power_w=45.0,
        kwh_cost=0.20,
        scan_root=tmp_path,
        cloud_rates={"cloud-ref": 1.25},
    )
    payload = result.to_dict()

    assert result.bench.path == newer
    assert payload["bench"]["decode_tps_p50"]["value"] == 20.0
    assert payload["bench"]["decode_tps_p50"]["trust"] == "banked"
    assert payload["local"]["energy_j_per_token"]["value"] == pytest.approx(2.25)
    assert payload["local"]["kwh_per_1m_output_tokens"]["value"] == pytest.approx(0.625)
    assert payload["local"]["usd_per_1m_output_tokens"]["value"] == pytest.approx(0.125)
    assert payload["local"]["usd_per_1m_output_tokens"]["trust"] == "projected"
    assert "power_w=45" in payload["local"]["usd_per_1m_output_tokens"]["source"]
    assert payload["assumptions"]["power_w"]["trust"] == "projected"
    assert payload["assumptions"]["kwh_cost"]["value"] == 0.20

    cloud = payload["cloud"][0]
    assert cloud["usd_per_1m_output_tokens"]["trust"] == "reference"
    assert cloud["usd_per_1m_output_tokens"]["trust"] != "banked"
    assert (
        cloud["usd_per_1m_output_tokens"]["source"]
        == "REFERENCE ONLY: placeholder list prices \u2014 EDIT/VERIFY before use"
    )
    assert cloud["local_is_x_cheaper"]["value"] == pytest.approx(10.0)
    assert cloud["local_is_x_cheaper"]["trust"] == "projected"
    assert (
        cloud["local_is_x_cheaper"]["source"]
        == "energy-only local cost (no hardware amortization/idle power) vs "
        "UNVERIFIED cloud list price"
    )


def test_cloud_rate_card_entries_are_reference_not_banked(tmp_path: Path) -> None:
    _write_bench(tmp_path / "bench.json", model="model-a", backend="mlx", decode_tps=50.0)

    payload = run_econ("model-a", scan_root=tmp_path).to_dict()

    assert payload["cloud"]
    for row in payload["cloud"]:
        assert row["usd_per_1m_output_tokens"]["trust"] == "reference"
        assert row["usd_per_1m_output_tokens"]["trust"] != "banked"


def test_no_bench_returns_exit_2_and_error(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(econ, "runs_root", lambda: tmp_path)

    assert cli.main(["econ", "--model", "missing-model", "--backend", "mlx"]) == 2

    captured = capsys.readouterr()
    assert "no bench found" in captured.err
    assert "macmaxx bench --model missing-model --backend mlx" in captured.err


def test_find_latest_bench_returns_none_when_missing(tmp_path: Path) -> None:
    assert find_latest_bench("missing-model", "mlx", scan_root=tmp_path) is None


def _write_bench(path: Path, model: str, backend: str, decode_tps: float) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": "macmaxx.bench.v1",
                "trust": "banked",
                "model": model,
                "backend": backend,
                "metrics": {
                    "decode_tps": {
                        "p50": {
                            "value": decode_tps,
                            "unit": "tok/s",
                            "trust": "banked",
                        }
                    }
                },
            }
        )
    )
