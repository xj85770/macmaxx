import json

from macmaxx import cli
from macmaxx.hardware import HardwareProfile, TaggedValue


def test_hardware_json_routing(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(cli, "detect_hardware", _hardware)
    assert cli.main(["hardware", "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["chip"]["value"] == "Apple Test"
    assert payload["ram_gb"]["trust"] == "banked"


def test_stub_exits_2(capsys) -> None:  # type: ignore[no-untyped-def]
    assert cli.main(["kv-sweep"]) == 2
    captured = capsys.readouterr()
    assert "not implemented until iter 2" in captured.out


def _hardware() -> HardwareProfile:
    return HardwareProfile(
        chip=TaggedValue("Apple Test", "measured", "banked"),
        model=TaggedValue("Mac Test", "measured", "banked"),
        ram_gb=TaggedValue(128.0, "measured", "banked", unit="GB"),
        performance_cores=TaggedValue(12, "measured", "banked", unit="cores"),
        efficiency_cores=TaggedValue(4, "measured", "banked", unit="cores"),
        memory_bandwidth_gbps=TaggedValue(None, "projected", "projected", unit="GB/s"),
    )
