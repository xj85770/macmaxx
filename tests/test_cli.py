import json
import re
from pathlib import Path

from macmaxx import cli
from macmaxx.backends.base import BackendUnavailable
from macmaxx.ceiling import CeilingError
from macmaxx.hardware import HardwareProfile, TaggedValue


def test_hardware_json_routing(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(cli, "detect_hardware", _hardware)
    assert cli.main(["hardware", "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["chip"]["value"] == "Apple Test"
    assert payload["ram_gb"]["trust"] == "banked"


def test_missing_top_level_command_exits_2(capsys) -> None:  # type: ignore[no-untyped-def]
    assert cli.main([]) == 2
    captured = capsys.readouterr()
    assert "usage: macmaxx" in _strip_ansi(captured.out)


def test_bench_backend_unavailable_is_clear_and_nonzero(
    monkeypatch,
    capsys,
) -> None:  # type: ignore[no-untyped-def]
    def unavailable_backend(name: str, model: str | None = None) -> object:
        del name, model
        raise BackendUnavailable("mlx", "install mlx-lm")

    monkeypatch.setattr(cli, "backend_for_name", unavailable_backend)

    assert cli.main(["bench", "--model", "missing-model", "--backend", "mlx"]) == 2

    captured = capsys.readouterr()
    assert "bench backend unavailable" in captured.err
    assert "install mlx-lm" in captured.err


def test_ceiling_missing_model_is_clear_and_nonzero(
    tmp_path: Path,
    capsys,
) -> None:  # type: ignore[no-untyped-def]
    missing_model = tmp_path / "missing-model"

    assert cli.main(["ceiling", "--model", str(missing_model), "--backend", "mlx"]) == 2

    captured = capsys.readouterr()
    assert "ceiling model not found" in captured.err
    assert str(missing_model) in captured.err


def test_sstream_physics_floor_nonzero_is_clear_and_nonzero(
    monkeypatch,
    capsys,
) -> None:  # type: ignore[no-untyped-def]
    def physics_failed(**kwargs) -> object:  # type: ignore[no-untyped-def]
        del kwargs
        raise CeilingError("physics-floor.py failed: bad args")

    monkeypatch.setattr(cli, "run_sstream", physics_failed)

    assert cli.main(["sstream", "--model", "model"]) == 1

    captured = capsys.readouterr()
    assert "sstream physics-floor non-zero exit" in captured.err
    assert "bad args" in captured.err


def _hardware() -> HardwareProfile:
    return HardwareProfile(
        chip=TaggedValue("Apple Test", "measured", "banked"),
        model=TaggedValue("Mac Test", "measured", "banked"),
        ram_gb=TaggedValue(128.0, "measured", "banked", unit="GB"),
        performance_cores=TaggedValue(12, "measured", "banked", unit="cores"),
        efficiency_cores=TaggedValue(4, "measured", "banked", unit="cores"),
        memory_bandwidth_gbps=TaggedValue(None, "projected", "projected", unit="GB/s"),
    )


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)
