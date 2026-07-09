import json
import struct
from pathlib import Path

import pytest

from macmaxx import sstream
from macmaxx.ceiling import (
    ModelReadEstimate,
    PhysicsResult,
    TaggedNumber,
    parse_physics_ceiling_tps,
)
from macmaxx.sstream import (
    NvmeReadMeasurement,
    estimate_streaming_model,
    measure_nvme_read_bandwidth,
    print_sstream_human,
    run_sstream,
)


def test_streaming_model_math() -> None:
    estimate = estimate_streaming_model(total_gb=100.0, active_gb=20.0, ram_budget_gb=60.0)

    assert estimate.resident_gb == 60.0
    assert estimate.overflow_gb == 40.0
    assert estimate.overflow_fraction == 0.4
    assert estimate.streamed_gb_per_token == 8.0
    assert not estimate.fits_in_ram


def test_fits_in_ram_prints_message_and_emits_no_stream_number(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    model_dir = tmp_path / "dense-model"
    model_dir.mkdir()
    _write_safetensors(model_dir / "model.safetensors", {"model.embed_tokens.weight": 100})

    def fail_physics(**kwargs) -> PhysicsResult:  # type: ignore[no-untyped-def]
        raise AssertionError(f"physics should not run for RAM-resident models: {kwargs}")

    monkeypatch.setattr(sstream, "run_physics_floor", fail_physics)

    result = run_sstream(str(model_dir), ram_gb=1.0, nvme_bw_gbps=99.0)
    human = print_sstream_human(result)
    payload = result.to_dict()

    assert "fits in RAM" in human
    assert "not disk-bound; see `macmaxx ceiling`" in human
    assert "stream_ceiling_tps" not in human
    assert "stream_ceiling_tps" not in payload
    assert "nvme_bw" not in payload
    assert "resident_gb" in payload
    assert "overflow_gb" in payload
    assert "streamed_gb_per_token" in payload
    assert "resident_gb" not in payload["streaming_model"]
    assert "overflow_gb" not in payload["streaming_model"]
    assert "streamed_gb_per_token" not in payload["streaming_model"]


def test_nvme_bw_tag_is_projected_by_default_and_banked_only_when_measured(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(sstream, "analyze_model", lambda *args, **kwargs: _model_read(tmp_path))
    monkeypatch.setattr(
        sstream,
        "run_physics_floor",
        lambda **kwargs: PhysicsResult(12.3, "Physics CEILING = 12.3 t/s max"),
    )
    monkeypatch.setattr(
        sstream,
        "measure_nvme_read_bandwidth",
        lambda path, **kwargs: NvmeReadMeasurement(
            7.5,
            path,
            100,
            1.0,
            "banked: test measurement",
        ),
    )

    default = run_sstream("model", ram_gb=50.0)
    measured = run_sstream("model", ram_gb=50.0, measure_nvme=True, nvme_path=str(tmp_path))

    assert default.nvme_bw is not None
    assert default.nvme_bw.value == 6.0
    assert default.nvme_bw.trust == "projected"
    assert default.stream_ceiling_tps is not None
    assert default.stream_ceiling_tps.trust == "projected"
    assert measured.nvme_bw is not None
    assert measured.nvme_bw.value == 7.5
    assert measured.nvme_bw.trust == "banked"
    payload = measured.to_dict()
    assert payload["nvme_measurement"]["bytes_read"]["value"] == 100
    assert payload["nvme_measurement"]["elapsed_s"]["value"] == 1.0
    assert measured.stream_ceiling_tps is not None
    assert measured.stream_ceiling_tps.trust == "projected"


def test_suspect_nvme_bandwidth_taints_stream_ceiling_and_inverse_table(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    suspect_source = sstream.NVME_CACHE_CONTAMINATED_SOURCE
    monkeypatch.setattr(sstream, "analyze_model", lambda *args, **kwargs: _model_read(tmp_path))
    monkeypatch.setattr(
        sstream,
        "run_physics_floor",
        lambda **kwargs: PhysicsResult(12.3, "Physics CEILING = 12.3 t/s max"),
    )
    monkeypatch.setattr(
        sstream,
        "measure_nvme_read_bandwidth",
        lambda path, **kwargs: NvmeReadMeasurement(
            20.0,
            path,
            100,
            1.0,
            suspect_source,
            trust="suspect",
        ),
    )

    result = run_sstream("model", ram_gb=50.0, measure_nvme=True, nvme_path=str(tmp_path))

    assert result.stream_ceiling_tps is not None
    assert result.stream_ceiling_tps.trust == "suspect"
    assert "cache-contaminated: >15 GB/s" in result.stream_ceiling_tps.source
    assert result.inverse_table[0].streamable_gb_per_token.trust == "suspect"
    assert "cache-contaminated: >15 GB/s" in result.inverse_table[0].streamable_gb_per_token.source


def test_nvme_measurement_over_physical_ceiling_is_suspect(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    existing = _sparse_file(tmp_path / "existing.bin", sstream.MIN_MEASURE_FILE_BYTES)

    def fake_read(path: Path, block_size: int, max_bytes: int) -> tuple[int, float]:
        del path, block_size, max_bytes
        return sstream.MIN_MEASURE_FILE_BYTES, 0.05

    monkeypatch.setattr(sstream, "_read_sequential", fake_read)

    measurement = measure_nvme_read_bandwidth(nvme_file=existing)

    assert measurement.gbps > 15.0
    assert measurement.trust == "suspect"
    assert "cache-contaminated" in measurement.source
    assert ">15 GB/s exceeds NVMe physical ceiling" in measurement.source


def test_nvme_measurement_plausible_read_is_banked(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    existing = _sparse_file(tmp_path / "existing.bin", sstream.MIN_MEASURE_FILE_BYTES)

    def fake_read(path: Path, block_size: int, max_bytes: int) -> tuple[int, float]:
        assert path == existing
        assert block_size == sstream.MEASURE_BLOCK_BYTES
        assert max_bytes == sstream.MAX_MEASURE_READ_BYTES
        return sstream.MIN_MEASURE_FILE_BYTES, 0.10

    monkeypatch.setattr(sstream, "_read_sequential", fake_read)

    measurement = measure_nvme_read_bandwidth(nvme_file=existing)

    assert measurement.gbps <= 15.0
    assert measurement.trust == "banked"
    assert "plausibility gate passed" in measurement.source


def test_nvme_measurement_rejects_tiny_files(tmp_path: Path) -> None:
    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"x")

    with pytest.raises(sstream.SStreamError, match="at least 1 GiB"):
        measure_nvme_read_bandwidth(nvme_file=tiny)


def test_nvme_file_is_read_instead_of_writing_temp_file(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    existing = _sparse_file(tmp_path / "existing.bin", sstream.MIN_MEASURE_FILE_BYTES)
    read_paths: list[Path] = []

    def fail_write(*args, **kwargs) -> Path:  # type: ignore[no-untyped-def]
        raise AssertionError("--nvme-file should bypass temp write")

    def fake_read(path: Path, block_size: int, max_bytes: int) -> tuple[int, float]:
        del block_size, max_bytes
        read_paths.append(path)
        return sstream.MIN_MEASURE_FILE_BYTES, 0.10

    monkeypatch.setattr(sstream, "_write_measure_file", fail_write)
    monkeypatch.setattr(sstream, "_read_sequential", fake_read)

    measurement = measure_nvme_read_bandwidth(tmp_path, nvme_file=existing)

    assert measurement.path == existing
    assert read_paths == [existing]
    assert measurement.trust == "banked"


def test_sstream_feeds_streamed_weights_to_physics_floor(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    captured: dict[str, float] = {}

    def fake_physics(**kwargs) -> PhysicsResult:  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        stdout = """
Physics CEILING (memory-bound decode throughput): 6 GB/s / 8 GB/tok = 0.75 t/s max
"""
        return PhysicsResult(parse_physics_ceiling_tps(stdout), stdout)

    monkeypatch.setattr(sstream, "analyze_model", lambda *args, **kwargs: _model_read(tmp_path))
    monkeypatch.setattr(sstream, "run_physics_floor", fake_physics)

    result = run_sstream("model", ram_gb=60.0, nvme_bw_gbps=6.0)

    assert captured == {
        "active_gb": 8.0,
        "hot_gb": 0.0,
        "routed_gb": 8.0,
        "bw_gbps": 6.0,
    }
    assert result.stream_ceiling_tps is not None
    assert result.stream_ceiling_tps.value == pytest.approx(0.75)
    assert result.inverse_table[0].streamable_gb_per_token.value == pytest.approx(0.6)


def _model_read(tmp_path: Path) -> ModelReadEstimate:
    model_path = tmp_path / "model"
    model_path.mkdir(exist_ok=True)
    weight_path = model_path / "weights.safetensors"
    weight_path.touch()
    return ModelReadEstimate(
        model="model",
        backend="mlx",
        path=model_path,
        searched_paths=(model_path,),
        weight_format="safetensors",
        weight_files=(weight_path,),
        total_gb=TaggedNumber(100.0, "GB", "banked", "test"),
        hot_gb=TaggedNumber(12.0, "GB", "projected", "test"),
        routed_gb=TaggedNumber(8.0, "GB", "projected", "test"),
        active_gb=TaggedNumber(20.0, "GB", "projected", "test"),
        moe=None,
        note=None,
    )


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


def _sparse_file(path: Path, size: int) -> Path:
    with path.open("wb") as handle:
        handle.truncate(size)
    return path
