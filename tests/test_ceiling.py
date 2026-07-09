import json
import struct
from pathlib import Path

import pytest

from macmaxx import ceiling
from macmaxx.ceiling import (
    BYTES_PER_GB,
    CPU_BW_PROXY_CEILING_SOURCE,
    CPU_BW_PROXY_SOURCE,
    PhysicsResult,
    TensorSpan,
    _gguf_tensor_spans,
    analyze_model,
    parse_physics_ceiling_tps,
    resolve_bandwidth,
    run_ceiling,
)


def test_resolve_shed_script_finds_vendored_shed(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("MACMAXX_SHED_DIR", raising=False)

    path = ceiling.resolve_shed_script("physics-floor.py")

    assert path == Path(ceiling.__file__).parent / "shed" / "physics-floor.py"


def test_analyze_model_treats_missing_moe_metadata_as_dense(tmp_path: Path) -> None:
    model_dir = tmp_path / "dense-model"
    model_dir.mkdir()
    weight_path = model_dir / "model.safetensors"
    _write_safetensors(weight_path, {"model.embed_tokens.weight": 100})

    estimate = analyze_model(str(model_dir))
    expected_gb = weight_path.stat().st_size / BYTES_PER_GB

    assert estimate.note == "treated as dense (no MoE metadata found)"
    assert estimate.total_gb.value == pytest.approx(expected_gb)
    assert estimate.hot_gb.value == pytest.approx(expected_gb)
    assert estimate.routed_gb.value == 0.0
    assert estimate.active_gb.value == pytest.approx(expected_gb)
    assert estimate.active_gb.trust == "banked"


def test_analyze_model_estimates_safetensors_moe_split(tmp_path: Path) -> None:
    model_dir = tmp_path / "moe-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"num_experts": 4, "num_experts_per_tok": 2})
    )
    weight_path = model_dir / "model.safetensors"
    _write_safetensors(
        weight_path,
        {
            "model.embed_tokens.weight": 100,
            "model.layers.0.mlp.experts.0.gate_proj.weight": 80,
            "model.layers.0.mlp.experts.1.gate_proj.weight": 80,
        },
    )

    estimate = analyze_model(str(model_dir))
    total_gb = weight_path.stat().st_size / BYTES_PER_GB
    routed_total_gb = total_gb * (160 / 260)
    expected_hot_gb = total_gb - routed_total_gb
    expected_active_routed_gb = routed_total_gb * (2 / 4)

    assert estimate.moe is not None
    assert estimate.moe.experts == 4
    assert estimate.moe.experts_per_tok == 2
    assert estimate.hot_gb.value == pytest.approx(expected_hot_gb)
    assert estimate.routed_gb.value == pytest.approx(expected_active_routed_gb)
    assert estimate.active_gb.value == pytest.approx(expected_hot_gb + expected_active_routed_gb)
    assert estimate.active_gb.trust == "projected"


def test_parse_physics_ceiling_tps() -> None:
    stdout = """
Physics CEILING (memory-bound decode throughput): 287 GB/s / 12.4 GB/tok = 23.1 t/s max

Speculative-decoding ceiling (lossless IF verify is exact):
"""

    assert parse_physics_ceiling_tps(stdout) == 23.1


def test_run_ceiling_marks_mlx_cpu_bw_as_projected_proxy(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    model_dir = tmp_path / "dense-model"
    model_dir.mkdir()
    _write_safetensors(model_dir / "model.safetensors", {"model.embed_tokens.weight": 100})

    monkeypatch.setattr(
        ceiling,
        "run_physics_floor",
        lambda **kwargs: PhysicsResult(42.0, "Physics CEILING = 42.0 t/s max"),
    )
    monkeypatch.setattr(ceiling, "find_recent_bench_comparison", lambda *args, **kwargs: None)

    result = run_ceiling(str(model_dir), backend="mlx")

    assert result.bandwidth_gbps.value == 287.0
    assert result.bandwidth_gbps.trust == "projected"
    assert result.bandwidth_gbps.source == CPU_BW_PROXY_SOURCE
    assert result.ceiling_tps.trust == "projected"
    assert result.ceiling_tps.source == CPU_BW_PROXY_CEILING_SOURCE


def test_resolve_bandwidth_trust_tags(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(ceiling, "measure_read_bandwidth", lambda: 333.0)

    default = resolve_bandwidth(None, False, backend="cpu")
    user_supplied = resolve_bandwidth(512.0, False, backend="cpu")
    measured = resolve_bandwidth(None, True, backend="cpu")

    assert default.value == 287.0
    assert default.trust == "projected"
    assert "gate: run --measure-bw on the matching compute path" in default.source
    assert user_supplied.trust == "user-supplied"
    assert "user-supplied" in user_supplied.source
    assert measured.value == 333.0
    assert measured.trust == "banked"


def test_gguf_tensor_spans_reads_synthetic_header(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    tensor_name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    tensor_bytes = 13
    header = b"".join(
        [
            b"GGUF",
            struct.pack("<IQQ", 3, 1, 0),
            _gguf_string(tensor_name),
            struct.pack("<I", 1),
            struct.pack("<Q", tensor_bytes),
            struct.pack("<I", 0),
            struct.pack("<Q", 0),
        ]
    )
    data_start = ((len(header) + 31) // 32) * 32
    path.write_bytes(header + (b"\0" * (data_start - len(header))) + (b"x" * tensor_bytes))

    assert _gguf_tensor_spans(path) == [TensorSpan(name=tensor_name, byte_size=tensor_bytes)]


def _write_safetensors(path: Path, tensors: dict[str, int]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, byte_size in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [byte_size],
            "data_offsets": [offset, offset + byte_size],
        }
        offset += byte_size
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\0" * offset))


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded
