from pathlib import Path

from macmaxx import cli
from macmaxx.skill import SKILL_MD


def test_skill_print_outputs_real_subcommands(capsys) -> None:  # type: ignore[no-untyped-def]
    assert cli.main(["skill", "print"]) == 0

    captured = capsys.readouterr()
    assert len(captured.out) > 100
    for command in (
        "hardware",
        "bench",
        "ceiling",
        "kv-sweep",
        "board",
        "sstream",
        "econ",
    ):
        assert f"macmaxx {command}" in captured.out
    for trust in (
        "banked",
        "projected",
        "foreign-unverified",
        "reference",
        "user-supplied",
        "suspect",
    ):
        assert f"`{trust}`" in captured.out


def test_skill_install_writes_skill_md(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    assert cli.main(["skill", "install", "--dir", str(tmp_path)]) == 0

    target = tmp_path / "macmaxx" / "SKILL.md"
    captured = capsys.readouterr()
    assert str(target) in captured.out
    assert target.exists()
    assert target.read_text() == SKILL_MD
    assert "name: macmaxx" in target.read_text()
