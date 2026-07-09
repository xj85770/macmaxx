import json
from pathlib import Path

import macmaxx.board as board
from macmaxx.board import build_leaderboard


def test_board_aggregates_and_skips_foreign_json(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(board, "runs_root", lambda: tmp_path)
    ours = {
        "schema": "macmaxx.bench.v1",
        "trust": "banked",
        "model": "model-a-4bit",
        "backend": "mlx",
        "quant": "4bit",
        "box": "Mac Test",
        "metrics": {
            "decode_tps": {"p50": {"value": 42.0}},
            "ttft_ms": {"p50": {"value": 12.0}},
            "prefill_tps": {"p50": {"value": 100.0}},
            "peak_wired_mem_gb": {"p50": {"value": 3.0}},
            "energy_j_per_token": {"p50": {"value": 1.0714, "trust": "projected"}},
        },
    }
    forged = {
        "schema": "macmaxx.bench.v1",
        "trust": "banked",
        "model": "forged-model",
        "backend": "mlx",
        "metrics": {
            "decode_tps": {"p50": {"value": 33.0}},
            "ttft_ms": {"p50": {"value": 13.0}},
        },
    }
    foreign = {
        "model": "model-b",
        "backend": "other",
        "tokens_per_second": 21.0,
        "trust": "banked",
    }
    skipped = {"hello": "world"}
    tokenizer = {"model": {"type": "BPE", "vocab": {"tps": 3}}, "value": 3}
    dict_model = {
        "model": {"type": "BPE", "vocab": {"hello": 0}},
        "tokens_per_second": 3,
    }
    nested_tps = {"model": "nested-tokenizer", "metadata": {"tps": 99.0}}
    index = {"model": "index-model", "tokens_per_second": 123.0}

    macmaxx_run_dir = tmp_path / "macmaxx"
    macmaxx_run_dir.mkdir()
    (macmaxx_run_dir / "ours.json").write_text(json.dumps(ours))
    (tmp_path / "forged.json").write_text(json.dumps(forged))
    (tmp_path / "foreign.json").write_text(json.dumps(foreign))
    (tmp_path / "skipped.json").write_text(json.dumps(skipped))
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "dict_model.json").write_text(json.dumps(dict_model))
    (tmp_path / "nested_tps.json").write_text(json.dumps(nested_tps))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    result = build_leaderboard(scan_root=tmp_path, output_path=tmp_path / "leaderboard.md")

    assert result.skipped_foreign == 5
    assert len(result.rows) == 3
    foreign_row = next(row for row in result.rows if row.model == "model-b")
    forged_row = next(row for row in result.rows if row.model == "forged-model")
    assert foreign_row.trust == "foreign-unverified"
    assert forged_row.trust == "foreign-unverified"
    assert "42.0000 [banked]" in result.markdown
    assert "33.0000 [foreign-unverified]" in result.markdown
    assert "33.0000 [banked]" not in result.markdown
    assert "1.0714 [projected]" in result.markdown
    assert "2 [foreign-unverified]" in result.markdown
    assert "21.0000 [foreign-unverified]" in result.markdown
    assert "21.0000 [banked]" not in result.markdown
    assert "Legend: banked = measured macmaxx result; foreign-unverified" in result.markdown
    assert "BPE" not in result.markdown
    assert "nested-tokenizer" not in result.markdown
    assert "index-model" not in result.markdown
    assert "Skipped foreign_json_without_tps: 5 [banked scan]" in result.markdown
    assert (tmp_path / "leaderboard.md").exists()
