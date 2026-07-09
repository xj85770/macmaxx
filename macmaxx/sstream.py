from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from macmaxx.ceiling import (
    BYTES_PER_GB,
    ModelReadEstimate,
    TaggedNumber,
    analyze_model,
    run_physics_floor,
)
from macmaxx.hardware import detect_hardware
from macmaxx.trust import Trust

_fcntl: Any | None
try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

DEFAULT_NVME_BW_GBPS = 6.0
DEFAULT_NVME_BW_SOURCE = (
    "assumed TB5-enclosure NVMe ~6 GB/s; a direct PCIe5 drive is ~12-14 GB/s "
    "— MEASURE the real 790 with --measure-nvme --nvme-file on an uncached large file "
    "when it lands (gate)."
)
RAM_HEADROOM_FRACTION = 0.85
STREAMING_MODEL_SOURCE = (
    "first-order: assumes overflow spread uniformly across hot+routed weights; "
    "a real loader pins hot weights so this over-estimates streamed bytes"
)
MEASURE_FILE_BYTES = 2 * 1024 * 1024 * 1024
MEASURE_BLOCK_BYTES = 16 * 1024 * 1024
MIN_MEASURE_FILE_BYTES = 1 * 1024 * 1024 * 1024
MAX_MEASURE_READ_BYTES = 8 * 1024 * 1024 * 1024
NVME_PLAUSIBLE_CEILING_GBPS = 15.0
INVERSE_TARGET_TPS = (10.0, 20.0, 40.0)
RAM_HEADROOM_SOURCE = (
    f"projected: derived from on-disk model size and RAM budget; "
    f"default RAM budget assumes RAM_HEADROOM_FRACTION={RAM_HEADROOM_FRACTION:.2f}"
)
NVME_CACHE_CONTAMINATED_SOURCE = (
    "cache-contaminated: >15 GB/s exceeds NVMe physical ceiling — likely served from "
    "unified memory; use --nvme-file on an uncached large file, or `sudo purge` before "
    "measuring"
)


class SStreamError(RuntimeError):
    pass


@dataclass(frozen=True)
class StreamingModelEstimate:
    total_gb: float
    active_gb: float
    ram_budget_gb: float
    resident_gb: float
    overflow_gb: float
    overflow_fraction: float
    streamed_gb_per_token: float
    fits_in_ram: bool
    source: str = STREAMING_MODEL_SOURCE

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "fits_in_ram": _tagged_dict(
                self.fits_in_ram,
                "bool",
                "projected",
                RAM_HEADROOM_SOURCE,
            ),
            "overflow_fraction": {
                "value": self.overflow_fraction,
                "trust": "projected",
                "source": "overflow_gb / total_gb",
            },
        }


@dataclass(frozen=True)
class NvmeReadMeasurement:
    gbps: float
    path: Path
    bytes_read: int
    elapsed_s: float
    source: str
    trust: Trust = "banked"

    def to_dict(self) -> dict[str, Any]:
        return {
            "gbps": _tagged_dict(self.gbps, "GB/s", self.trust, self.source),
            "path": {
                "value": str(self.path),
                "unit": "path",
                "trust": self.trust,
                "source": self.source,
            },
            "bytes_read": _tagged_dict(self.bytes_read, "bytes", self.trust, self.source),
            "elapsed_s": _tagged_dict(self.elapsed_s, "s", self.trust, self.source),
        }


@dataclass(frozen=True)
class ResolvedNvmeBandwidth:
    bandwidth: TaggedNumber
    measurement: NvmeReadMeasurement | None


@dataclass(frozen=True)
class InverseStreamRow:
    target_tps: float
    streamable_gb_per_token: TaggedNumber

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_tps": {
                "value": self.target_tps,
                "unit": "tok/s",
                "trust": self.streamable_gb_per_token.trust,
                "source": self.streamable_gb_per_token.source,
            },
            "streamable_gb_per_token": self.streamable_gb_per_token.to_dict(),
        }


@dataclass(frozen=True)
class SStreamResult:
    model_read: ModelReadEstimate
    ram_budget_gb: TaggedNumber
    streaming_model: StreamingModelEstimate
    nvme_bw: TaggedNumber | None
    nvme_measurement: NvmeReadMeasurement | None
    stream_ceiling_tps: TaggedNumber | None
    physics_stdout: str | None
    inverse_table: tuple[InverseStreamRow, ...]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "macmaxx.sstream.v1",
            "model": self.model_read.model,
            "backend": self.model_read.backend,
            "model_read": self.model_read.to_dict(),
            "total_gb": self.model_read.total_gb.to_dict(),
            "hot_gb": self.model_read.hot_gb.to_dict(),
            "routed_gb": self.model_read.routed_gb.to_dict(),
            "active_gb": self.model_read.active_gb.to_dict(),
            "ram_budget_gb": self.ram_budget_gb.to_dict(),
            "streaming_model": self.streaming_model.to_dict(),
            "resident_gb": _tagged_dict(
                self.streaming_model.resident_gb,
                "GB",
                "projected",
                RAM_HEADROOM_SOURCE,
            ),
            "overflow_gb": _tagged_dict(
                self.streaming_model.overflow_gb,
                "GB",
                "projected",
                RAM_HEADROOM_SOURCE,
            ),
            "streamed_gb_per_token": _tagged_dict(
                self.streaming_model.streamed_gb_per_token,
                "GB/token",
                "projected",
                self.streaming_model.source,
            ),
        }
        if self.streaming_model.fits_in_ram:
            payload["message"] = _fits_in_ram_message(
                self.model_read.total_gb.value,
                self.ram_budget_gb.value,
            )
        if self.nvme_bw is not None:
            payload["nvme_bw"] = self.nvme_bw.to_dict()
        if self.nvme_measurement is not None:
            payload["nvme_measurement"] = self.nvme_measurement.to_dict()
        if self.stream_ceiling_tps is not None:
            payload["stream_ceiling_tps"] = self.stream_ceiling_tps.to_dict()
        if self.physics_stdout is not None:
            payload["physics_floor_stdout"] = self.physics_stdout
        if self.inverse_table:
            payload["inverse_table"] = [row.to_dict() for row in self.inverse_table]
        return payload


def run_sstream(
    model: str,
    nvme_path: str | None = None,
    nvme_file: str | None = None,
    nvme_bw_gbps: float | None = None,
    measure_nvme: bool = False,
    ram_gb: float | None = None,
    backend: str = "mlx",
) -> SStreamResult:
    if backend != "mlx":
        raise SStreamError(f"unsupported backend for sstream: {backend}")
    if measure_nvme and nvme_bw_gbps is not None:
        raise SStreamError("--measure-nvme and --nvme-bw are mutually exclusive")
    if nvme_file is not None and not measure_nvme:
        raise SStreamError("--nvme-file requires --measure-nvme")

    model_read = analyze_model(model, backend=backend)
    ram_budget = resolve_ram_budget(ram_gb)
    streaming_model = estimate_streaming_model(
        total_gb=model_read.total_gb.value,
        active_gb=model_read.active_gb.value,
        ram_budget_gb=ram_budget.value,
    )

    if streaming_model.fits_in_ram:
        return SStreamResult(
            model_read=model_read,
            ram_budget_gb=ram_budget,
            streaming_model=streaming_model,
            nvme_bw=None,
            nvme_measurement=None,
            stream_ceiling_tps=None,
            physics_stdout=None,
            inverse_table=(),
        )

    nvme = _resolve_nvme_bandwidth(
        nvme_bw_gbps=nvme_bw_gbps,
        measure_nvme=measure_nvme,
        nvme_path=nvme_path,
        nvme_file=nvme_file,
    )
    physics = run_physics_floor(
        active_gb=streaming_model.streamed_gb_per_token,
        hot_gb=0.0,
        routed_gb=streaming_model.streamed_gb_per_token,
        bw_gbps=nvme.bandwidth.value,
    )
    stream_ceiling_trust: Trust = "suspect" if nvme.bandwidth.trust == "suspect" else "projected"
    if stream_ceiling_trust == "suspect":
        ceiling_source = (
            "suspect: derived from suspect NVMe bw and proportional streamed GB/token via "
            f"physics-floor.py; {nvme.bandwidth.source}; gate for banked t/s is measured "
            "streamed GB/token from a real streaming run"
        )
    else:
        ceiling_source = (
            "projected: derived from NVMe bw and proportional streamed GB/token via "
            "physics-floor.py; gate for banked t/s is measured streamed GB/token from a "
            "real streaming run"
        )
    stream_ceiling = TaggedNumber(
        physics.ceiling_tps,
        "tok/s",
        stream_ceiling_trust,
        ceiling_source,
    )
    return SStreamResult(
        model_read=model_read,
        ram_budget_gb=ram_budget,
        streaming_model=streaming_model,
        nvme_bw=nvme.bandwidth,
        nvme_measurement=nvme.measurement,
        stream_ceiling_tps=stream_ceiling,
        physics_stdout=physics.stdout,
        inverse_table=build_inverse_table(nvme.bandwidth),
    )


def estimate_streaming_model(
    total_gb: float,
    active_gb: float,
    ram_budget_gb: float,
) -> StreamingModelEstimate:
    if total_gb <= 0:
        raise SStreamError("total_gb must be greater than 0")
    if active_gb < 0:
        raise SStreamError("active_gb must be non-negative")
    if ram_budget_gb <= 0:
        raise SStreamError("ram_gb must be greater than 0")

    resident_gb = min(total_gb, ram_budget_gb)
    overflow_gb = max(0.0, total_gb - ram_budget_gb)
    overflow_fraction = overflow_gb / total_gb
    streamed_gb_per_token = active_gb * overflow_fraction
    return StreamingModelEstimate(
        total_gb=total_gb,
        active_gb=active_gb,
        ram_budget_gb=ram_budget_gb,
        resident_gb=resident_gb,
        overflow_gb=overflow_gb,
        overflow_fraction=overflow_fraction,
        streamed_gb_per_token=streamed_gb_per_token,
        fits_in_ram=total_gb <= ram_budget_gb,
    )


def resolve_ram_budget(ram_gb: float | None) -> TaggedNumber:
    if ram_gb is not None:
        if ram_gb <= 0:
            raise SStreamError("--ram-gb must be greater than 0")
        return TaggedNumber(ram_gb, "GB", "user-supplied", "user-supplied RAM budget (--ram-gb)")

    try:
        hardware = detect_hardware()
    except Exception as exc:
        raise SStreamError(f"could not detect unified RAM; pass --ram-gb: {exc}") from exc

    total_ram = hardware.ram_gb.value
    if total_ram <= 0:
        raise SStreamError("could not detect unified RAM; pass --ram-gb")
    budget = total_ram * RAM_HEADROOM_FRACTION
    return TaggedNumber(
        budget,
        "GB",
        "projected",
        (
            f"projected: RAM_HEADROOM_FRACTION={RAM_HEADROOM_FRACTION:.2f} * "
            f"detected unified RAM ({total_ram:.4f} GB)"
        ),
    )


def resolve_nvme_bandwidth(
    nvme_bw_gbps: float | None,
    measure_nvme: bool,
    nvme_path: str | None,
    nvme_file: str | None = None,
) -> TaggedNumber:
    return _resolve_nvme_bandwidth(
        nvme_bw_gbps=nvme_bw_gbps,
        measure_nvme=measure_nvme,
        nvme_path=nvme_path,
        nvme_file=nvme_file,
    ).bandwidth


def _resolve_nvme_bandwidth(
    nvme_bw_gbps: float | None,
    measure_nvme: bool,
    nvme_path: str | None,
    nvme_file: str | None = None,
) -> ResolvedNvmeBandwidth:
    if measure_nvme:
        if nvme_path is None and nvme_file is None:
            raise SStreamError("--measure-nvme requires --nvme-file or --nvme-path")
        if nvme_file is None:
            if nvme_path is None:
                raise SStreamError("--measure-nvme requires --nvme-file or --nvme-path")
            measurement = measure_nvme_read_bandwidth(Path(nvme_path).expanduser())
        else:
            measurement = measure_nvme_read_bandwidth(
                None if nvme_path is None else Path(nvme_path).expanduser(),
                nvme_file=Path(nvme_file).expanduser(),
            )
        return ResolvedNvmeBandwidth(
            TaggedNumber(measurement.gbps, "GB/s", measurement.trust, measurement.source),
            measurement,
        )

    if nvme_bw_gbps is not None:
        if nvme_bw_gbps <= 0:
            raise SStreamError("--nvme-bw must be greater than 0")
        return ResolvedNvmeBandwidth(
            TaggedNumber(
                nvme_bw_gbps,
                "GB/s",
                "projected",
                "projected: user-supplied nvme bw",
            ),
            None,
        )

    return ResolvedNvmeBandwidth(
        TaggedNumber(
            DEFAULT_NVME_BW_GBPS,
            "GB/s",
            "projected",
            f"projected: {DEFAULT_NVME_BW_SOURCE}",
        ),
        None,
    )


def measure_nvme_read_bandwidth(
    nvme_path: Path | None = None,
    file_size_bytes: int = MEASURE_FILE_BYTES,
    block_size_bytes: int = MEASURE_BLOCK_BYTES,
    nvme_file: Path | None = None,
) -> NvmeReadMeasurement:
    if file_size_bytes <= 0:
        raise SStreamError("file_size_bytes must be greater than 0")
    if file_size_bytes < MIN_MEASURE_FILE_BYTES:
        raise SStreamError("file_size_bytes must be at least 1 GiB to avoid timer noise")
    if block_size_bytes <= 0:
        raise SStreamError("block_size_bytes must be greater than 0")
    if nvme_file is None and nvme_path is None:
        raise SStreamError("--measure-nvme requires --nvme-file or --nvme-path")

    cleanup = False
    if nvme_file is not None:
        source_path = _validated_measure_file(nvme_file, flag="--nvme-file")
        source_prefix = "banked: sequential read bench of existing --nvme-file"
    elif nvme_path is None:
        raise SStreamError("--measure-nvme requires --nvme-file or --nvme-path")
    elif not nvme_path.exists():
        raise SStreamError(f"--nvme-path does not exist: {nvme_path}")
    elif nvme_path.is_dir():
        try:
            source_path = _write_measure_file(nvme_path, file_size_bytes, block_size_bytes)
        except OSError as exc:
            raise SStreamError(
                f"could not write temp bench file under {nvme_path}: {exc}; "
                "pass --nvme-file PATH for an existing >=1 GiB file"
            ) from exc
        cleanup = True
        source_prefix = (
            "banked: sequential read bench of temp write-then-read file; "
            "write-then-read is cache-suspect on big-RAM Macs without purge"
        )
    elif nvme_path.is_file():
        source_path = _validated_measure_file(nvme_path, flag="--nvme-path")
        source_prefix = "banked: sequential read bench of existing --nvme-path file"
    else:
        raise SStreamError(f"--nvme-path is not a file or directory: {nvme_path}")

    try:
        bytes_read, elapsed_s = _read_sequential(
            source_path,
            block_size_bytes,
            max_bytes=MAX_MEASURE_READ_BYTES,
        )
    finally:
        if cleanup:
            source_path.unlink(missing_ok=True)

    if bytes_read <= 0:
        raise SStreamError(f"read bench produced zero bytes: {source_path}")
    gbps = bytes_read / BYTES_PER_GB / elapsed_s
    if gbps > NVME_PLAUSIBLE_CEILING_GBPS:
        return NvmeReadMeasurement(
            gbps=gbps,
            path=source_path,
            bytes_read=bytes_read,
            elapsed_s=elapsed_s,
            source=f"{NVME_CACHE_CONTAMINATED_SOURCE}; path={source_path}",
            trust="suspect",
        )

    source = (
        f"{source_prefix} on {source_path}; "
        f"F_NOCACHE best-effort; read capped at {MAX_MEASURE_READ_BYTES // (1024 ** 3)} GiB; "
        f"plausibility gate passed (<= {NVME_PLAUSIBLE_CEILING_GBPS:g} GB/s)"
    )
    return NvmeReadMeasurement(
        gbps=gbps,
        path=source_path,
        bytes_read=bytes_read,
        elapsed_s=elapsed_s,
        source=source,
    )


def build_inverse_table(
    nvme_bw: TaggedNumber,
    targets_tps: tuple[float, ...] = INVERSE_TARGET_TPS,
) -> tuple[InverseStreamRow, ...]:
    rows: list[InverseStreamRow] = []
    if nvme_bw.trust == "banked":
        trust: Trust = "banked"
        source = "banked: max streamed GB/token = measured NVMe GB/s / target tok/s"
    elif nvme_bw.trust == "suspect":
        trust = "suspect"
        source = (
            "suspect: max streamed GB/token = suspect NVMe GB/s / target tok/s; "
            f"{nvme_bw.source}"
        )
    else:
        trust = "projected"
        source = "projected: max streamed GB/token = NVMe GB/s / target tok/s"
    for target in targets_tps:
        if target <= 0:
            raise SStreamError("inverse target tok/s must be greater than 0")
        rows.append(
            InverseStreamRow(
                target_tps=target,
                streamable_gb_per_token=TaggedNumber(
                    nvme_bw.value / target,
                    "GB/token",
                    trust,
                    source,
                ),
            )
        )
    return tuple(rows)


def print_sstream_human(result: SStreamResult) -> str:
    read = result.model_read
    lines = [
        f"model: {read.model}",
        f"backend: {read.backend}",
        f"model_path: {read.path} [banked/located on disk]",
        f"total_gb: {_format_tagged(read.total_gb)}",
        f"hot_gb: {_format_tagged(read.hot_gb)}",
        f"routed_gb: {_format_tagged(read.routed_gb)}",
        f"active_gb: {_format_tagged(read.active_gb)}",
        f"ram_budget_gb: {_format_tagged(result.ram_budget_gb)}",
        f"resident_gb: {result.streaming_model.resident_gb:.4f} GB",
        f"overflow_gb: {result.streaming_model.overflow_gb:.4f} GB",
        (
            "streamed_gb_per_token: "
            f"{result.streaming_model.streamed_gb_per_token:.4f} GB/token "
            f"[projected/{result.streaming_model.source}]"
        ),
    ]
    if read.note is not None:
        lines.append(f"note: {read.note}")
    if result.streaming_model.fits_in_ram:
        lines.append(_fits_in_ram_message(read.total_gb.value, result.ram_budget_gb.value))
        return "\n".join(lines)

    if result.nvme_bw is not None:
        lines.append(f"nvme_bw: {_format_tagged(result.nvme_bw)}")
    if result.stream_ceiling_tps is not None:
        lines.append(f"stream_ceiling_tps: {_format_tagged(result.stream_ceiling_tps)}")
    if result.inverse_table:
        lines.append("largest streamable weight at target decode:")
        for row in result.inverse_table:
            target = f"{row.target_tps:g}"
            lines.append(
                f"  {target} tok/s: {_format_tagged(row.streamable_gb_per_token)}"
            )
    return "\n".join(lines)


def _write_measure_file(directory: Path, file_size_bytes: int, block_size_bytes: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    chunk = b"x" * min(block_size_bytes, file_size_bytes)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=directory,
        prefix=".macmaxx-sstream-",
        suffix=".bin",
        delete=False,
    ) as handle:
        path = Path(handle.name)
        remaining = file_size_bytes
        while remaining > 0:
            write_size = min(remaining, len(chunk))
            handle.write(chunk[:write_size])
            remaining -= write_size
        handle.flush()
        os.fsync(handle.fileno())
    return path


def _read_sequential(path: Path, block_size_bytes: int, max_bytes: int) -> tuple[int, float]:
    bytes_read = 0
    start = time.perf_counter()
    with path.open("rb", buffering=0) as handle:
        _set_read_nocache_best_effort(handle.fileno())
        while bytes_read < max_bytes:
            read_size = min(block_size_bytes, max_bytes - bytes_read)
            block = handle.read(read_size)
            if not block:
                break
            bytes_read += len(block)
    elapsed_s = max(time.perf_counter() - start, 1e-9)
    return bytes_read, elapsed_s


def _set_read_nocache_best_effort(fd: int) -> None:
    if _fcntl is None:
        return
    nocache = getattr(_fcntl, "F_NOCACHE", None)
    if nocache is None:
        return
    try:
        _fcntl.fcntl(fd, nocache, 1)
    except OSError:
        return


def _validated_measure_file(path: Path, flag: str) -> Path:
    if not path.exists():
        raise SStreamError(f"{flag} does not exist: {path}")
    if not path.is_file():
        raise SStreamError(f"{flag} is not a file: {path}")
    size = path.stat().st_size
    if size < MIN_MEASURE_FILE_BYTES:
        raise SStreamError(
            f"{flag} must be at least 1 GiB to avoid timer noise; got "
            f"{size / (1024 ** 3):.4f} GiB: {path}"
        )
    return path


def _fits_in_ram_message(total_gb: float, ram_budget_gb: float) -> str:
    return (
        f"fits in RAM ({total_gb:.4f} <= {ram_budget_gb:.4f}) "
        f"using RAM_HEADROOM_FRACTION={RAM_HEADROOM_FRACTION:.2f} budget "
        "— not disk-bound; see `macmaxx ceiling` for the RAM-path ceiling."
    )


def _format_tagged(value: TaggedNumber) -> str:
    return f"{value.value:.4f} {value.unit} [{value.trust}/{value.source}]"


def _tagged_dict(value: float | bool, unit: str, trust: Trust, source: str) -> dict[str, Any]:
    return {
        "value": value,
        "unit": unit,
        "trust": trust,
        "source": source,
    }
