from __future__ import annotations

import json
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

from macmaxx.bench import runs_root
from macmaxx.trust import Trust

SHED_ENV_VAR = "MACMAXX_SHED_DIR"
VENDORED_SHED_DIR = Path(__file__).parent / "shed"
LEGACY_SHED_DIR = Path.home() / ".claude" / "skills" / "kingship" / "scripts"
PHYSICS_FLOOR_SCRIPT = "physics-floor.py"
MEMBW_READ_SCRIPT = "membw_read.c"
GGUF_META_SCRIPT = "gguf-meta.py"
DEFAULT_BW_GBPS = 287.0
DEFAULT_BW_SOURCE = (
    "projected: DEFAULT_BW_GBPS compile-time fallback; "
    "gate: run --measure-bw on the matching compute path"
)
CPU_BW_PROXY_SOURCE = (
    "projected: CPU-read proxy (membw_read); GPU/Metal read bw unmeasured "
    "\u2014 gate: measure Metal bandwidth"
)
CPU_BW_PROXY_CEILING_SOURCE = "projected (CPU-bw proxy)"
GPU_BACKENDS = {"mlx"}
BYTES_PER_GB = 1_000_000_000

_CEILING_RE = re.compile(r"=\s*([0-9]+(?:\.[0-9]+)?)\s+t/s\s+max")
_MEMBW_RE = re.compile(r"->\s*([0-9]+(?:\.[0-9]+)?)\s+GB/s read bandwidth")
_GGUF_MOE_RE = re.compile(r"MoE:\s+experts=(\d+)\s+used=(\d+)")
_ROUTED_EXPERT_RE = re.compile(r"(?:^|[._])experts[._]\d|ffn_(?:gate|up|down)_exps")
_SHARED_EXPERT_RE = re.compile(r"shared[_-]?experts?|shexp")


class CeilingError(RuntimeError):
    pass


@dataclass(frozen=True)
class TaggedNumber:
    value: float
    unit: str
    trust: Trust
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "trust": self.trust,
            "source": self.source,
        }


@dataclass(frozen=True)
class ModelLocation:
    path: Path
    searched_paths: tuple[Path, ...]


@dataclass(frozen=True)
class MoeMetadata:
    experts: int
    experts_per_tok: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "experts": self.experts,
            "experts_per_tok": self.experts_per_tok,
            "source": self.source,
        }


@dataclass(frozen=True)
class TensorSpan:
    name: str
    byte_size: int


@dataclass(frozen=True)
class TensorByteTotals:
    total_bytes: int
    routed_bytes: int


@dataclass(frozen=True)
class ModelReadEstimate:
    model: str
    backend: str
    path: Path
    searched_paths: tuple[Path, ...]
    weight_format: str
    weight_files: tuple[Path, ...]
    total_gb: TaggedNumber
    hot_gb: TaggedNumber
    routed_gb: TaggedNumber
    active_gb: TaggedNumber
    moe: MoeMetadata | None
    note: str | None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "backend": self.backend,
            "model_path": {
                "value": str(self.path),
                "trust": "banked",
                "source": "located on disk",
            },
            "searched_paths": [str(path) for path in self.searched_paths],
            "weight_format": self.weight_format,
            "weight_files": [str(path) for path in self.weight_files],
            "total_gb": self.total_gb.to_dict(),
            "hot_gb": self.hot_gb.to_dict(),
            "routed_gb": self.routed_gb.to_dict(),
            "active_gb": self.active_gb.to_dict(),
            "moe": None if self.moe is None else self.moe.to_dict(),
        }
        if self.note is not None:
            payload["note"] = self.note
        return payload


@dataclass(frozen=True)
class PhysicsResult:
    ceiling_tps: float
    stdout: str


@dataclass(frozen=True)
class BenchComparison:
    path: Path
    measured_tps: float
    ceiling_tps: float
    percent_of_ceiling: float
    exceeds_ceiling: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "measured_tps": {
                "value": self.measured_tps,
                "unit": "tok/s",
                "trust": "banked",
                "source": "recent macmaxx bench p50 decode",
            },
            "percent_of_ceiling": self.percent_of_ceiling,
            "exceeds_ceiling": self.exceeds_ceiling,
        }


@dataclass(frozen=True)
class CeilingResult:
    model_read: ModelReadEstimate
    bandwidth_gbps: TaggedNumber
    ceiling_tps: TaggedNumber
    physics_stdout: str
    comparison: BenchComparison | None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "macmaxx.ceiling.v1",
            "model": self.model_read.model,
            "backend": self.model_read.backend,
            "model_read": self.model_read.to_dict(),
            "bandwidth_gbps": self.bandwidth_gbps.to_dict(),
            "ceiling_tps": self.ceiling_tps.to_dict(),
            "physics_floor_stdout": self.physics_stdout,
        }
        if self.comparison is not None:
            payload["comparison"] = self.comparison.to_dict()
        return payload


def run_ceiling(
    model: str,
    backend: str = "mlx",
    bw_gbps: float | None = None,
    measure_bw: bool = False,
    bw_path: str = "cpu",
) -> CeilingResult:
    if backend != "mlx":
        raise CeilingError(f"unsupported backend for ceiling: {backend}")

    model_read = analyze_model(model, backend)
    bandwidth = resolve_bandwidth(bw_gbps, measure_bw, backend=backend, bw_path=bw_path)
    physics = run_physics_floor(
        active_gb=model_read.active_gb.value,
        hot_gb=model_read.hot_gb.value,
        routed_gb=model_read.routed_gb.value,
        bw_gbps=bandwidth.value,
    )
    ceiling_trust: Trust = (
        "banked"
        if bandwidth.trust == "banked" and model_read.active_gb.trust == "banked"
        else "projected"
    )
    if bandwidth.source == CPU_BW_PROXY_SOURCE:
        ceiling_source = CPU_BW_PROXY_CEILING_SOURCE
    else:
        ceiling_source = (
            "derived from banked inputs via physics-floor.py"
            if ceiling_trust == "banked"
            else "derived from banked/projected inputs via physics-floor.py"
        )
    ceiling = TaggedNumber(physics.ceiling_tps, "tok/s", ceiling_trust, ceiling_source)
    comparison = find_recent_bench_comparison(model, backend, physics.ceiling_tps)
    return CeilingResult(
        model_read=model_read,
        bandwidth_gbps=bandwidth,
        ceiling_tps=ceiling,
        physics_stdout=physics.stdout,
        comparison=comparison,
    )


def analyze_model(model: str, backend: str = "mlx") -> ModelReadEstimate:
    location = locate_model(model)
    weight_format, weight_files = find_weight_files(location.path, backend)
    total_bytes = sum(path.stat().st_size for path in weight_files)
    if total_bytes <= 0:
        raise CeilingError(f"model weights are empty: {location.path}")

    total_gb = total_bytes / BYTES_PER_GB
    total = TaggedNumber(total_gb, "GB", "banked", "measured-from-disk")
    moe = find_moe_metadata(location.path, weight_format, weight_files)
    if moe is None:
        note = "treated as dense (no MoE metadata found)"
        return _dense_estimate(model, backend, location, weight_format, weight_files, total, note)

    tensor_totals = tensor_byte_totals(weight_files, weight_format)
    if tensor_totals.total_bytes <= 0 or tensor_totals.routed_bytes <= 0:
        note = "treated as dense (MoE metadata found, but routed tensor sizes unavailable)"
        return _dense_estimate(model, backend, location, weight_format, weight_files, total, note)

    routed_total_gb = total_gb * (tensor_totals.routed_bytes / tensor_totals.total_bytes)
    hot_gb = total_gb - routed_total_gb
    active_routed_gb = routed_total_gb * (moe.experts_per_tok / moe.experts)
    active_gb = hot_gb + active_routed_gb
    source = f"estimated MoE split from {moe.source}"
    return ModelReadEstimate(
        model=model,
        backend=backend,
        path=location.path,
        searched_paths=location.searched_paths,
        weight_format=weight_format,
        weight_files=weight_files,
        total_gb=total,
        hot_gb=TaggedNumber(hot_gb, "GB", "projected", source),
        routed_gb=TaggedNumber(active_routed_gb, "GB", "projected", source),
        active_gb=TaggedNumber(active_gb, "GB", "projected", source),
        moe=moe,
        note=None,
    )


def locate_model(model: str) -> ModelLocation:
    searched: list[Path] = []
    raw_path = Path(model).expanduser()
    searched.append(raw_path)
    if raw_path.exists():
        return ModelLocation(raw_path.resolve(), tuple(searched))

    models_root = Path.home() / "models"
    for candidate in (models_root / model, models_root / model.replace("/", "--")):
        expanded = candidate.expanduser()
        searched.append(expanded)
        if expanded.exists():
            return ModelLocation(expanded.resolve(), tuple(searched))

    hf_location = _locate_hf_model(model, searched)
    if hf_location is not None:
        return hf_location

    checked = "\n".join(f"  - {path}" for path in searched)
    raise CeilingError(f"model not found on disk. Checked:\n{checked}")


def find_weight_files(model_path: Path, backend: str) -> tuple[str, tuple[Path, ...]]:
    if model_path.is_file():
        suffix = model_path.suffix.lower()
        if suffix == ".safetensors":
            return "safetensors", (model_path,)
        if suffix == ".gguf":
            return "gguf", (model_path,)
        raise CeilingError(f"unsupported model weight file: {model_path}")

    safetensors = tuple(sorted(model_path.rglob("*.safetensors")))
    if backend == "mlx" and safetensors:
        return "safetensors", safetensors

    ggufs = tuple(sorted(model_path.rglob("*.gguf")))
    if ggufs:
        return "gguf", ggufs
    if safetensors:
        return "safetensors", safetensors

    raise CeilingError(f"no model weights found under {model_path} (*.safetensors or *.gguf)")


def find_moe_metadata(
    model_path: Path, weight_format: str, weight_files: tuple[Path, ...]
) -> MoeMetadata | None:
    if weight_format == "gguf":
        return _gguf_moe_metadata(weight_files)
    return _config_moe_metadata(model_path if model_path.is_dir() else model_path.parent)


def tensor_byte_totals(weight_files: tuple[Path, ...], weight_format: str) -> TensorByteTotals:
    spans: list[TensorSpan] = []
    for path in weight_files:
        if weight_format == "safetensors":
            spans.extend(_safetensors_tensor_spans(path))
        elif weight_format == "gguf":
            spans.extend(_gguf_tensor_spans(path))
    return TensorByteTotals(
        total_bytes=sum(span.byte_size for span in spans),
        routed_bytes=sum(span.byte_size for span in spans if is_routed_expert_tensor(span.name)),
    )


def is_routed_expert_tensor(name: str) -> bool:
    lowered = name.lower()
    if _SHARED_EXPERT_RE.search(lowered) is not None:
        return False
    return _ROUTED_EXPERT_RE.search(lowered) is not None or ".experts." in lowered


def resolve_bandwidth(
    bw_gbps: float | None,
    measure_bw: bool,
    backend: str = "mlx",
    bw_path: str = "cpu",
) -> TaggedNumber:
    if bw_path not in {"cpu", "gpu"}:
        raise CeilingError("--bw-path must be cpu or gpu")
    if bw_path == "gpu" and bw_gbps is None:
        raise CeilingError("--bw-path gpu requires an explicitly supplied --bw GPU figure")

    if measure_bw:
        measured = measure_read_bandwidth()
        bandwidth = TaggedNumber(measured, "GB/s", "banked", "banked: membw_read fresh")
        bandwidth_path = "cpu"
    elif bw_gbps is not None:
        if bw_gbps <= 0:
            raise CeilingError("--bw must be greater than 0")
        source = (
            "user-supplied GPU read bandwidth (--bw-path gpu)"
            if bw_path == "gpu"
            else "user-supplied CPU read bandwidth (--bw-path cpu)"
        )
        bandwidth = TaggedNumber(bw_gbps, "GB/s", "user-supplied", source)
        bandwidth_path = bw_path
    else:
        bandwidth = TaggedNumber(DEFAULT_BW_GBPS, "GB/s", "projected", DEFAULT_BW_SOURCE)
        bandwidth_path = "cpu"

    if backend in GPU_BACKENDS and bandwidth_path != "gpu":
        return TaggedNumber(bandwidth.value, bandwidth.unit, "projected", CPU_BW_PROXY_SOURCE)
    return bandwidth


def measure_read_bandwidth(cache_dir: Path | None = None) -> float:
    membw_read_source = resolve_shed_script(MEMBW_READ_SCRIPT)
    cache_root = _cache_dir() if cache_dir is None else cache_dir
    cache_root.mkdir(parents=True, exist_ok=True)
    binary = cache_root / "membw_read"
    if not binary.exists() or binary.stat().st_mtime < membw_read_source.stat().st_mtime:
        compile_proc = subprocess.run(
            ["cc", "-O3", "-o", str(binary), str(membw_read_source)],
            capture_output=True,
            text=True,
            check=False,
        )
        if compile_proc.returncode != 0:
            stderr = compile_proc.stderr.strip() or compile_proc.stdout.strip()
            raise CeilingError(f"membw_read compile failed: {stderr}")

    run_proc = subprocess.run(
        [str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    if run_proc.returncode != 0:
        stderr = run_proc.stderr.strip() or run_proc.stdout.strip()
        raise CeilingError(f"membw_read failed: {stderr}")
    return parse_membw_read_gbps(run_proc.stdout)


def run_physics_floor(
    active_gb: float,
    hot_gb: float,
    routed_gb: float,
    bw_gbps: float,
) -> PhysicsResult:
    physics_floor_path = resolve_shed_script(PHYSICS_FLOOR_SCRIPT)
    proc = subprocess.run(
        [
            "python3",
            str(physics_floor_path),
            "--active-gb",
            str(active_gb),
            "--hot-gb",
            str(hot_gb),
            "--routed-gb",
            str(routed_gb),
            "--bw",
            str(bw_gbps),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip()
        raise CeilingError(f"physics-floor.py failed: {stderr}")
    return PhysicsResult(parse_physics_ceiling_tps(proc.stdout), proc.stdout)


def parse_physics_ceiling_tps(stdout: str) -> float:
    for line in stdout.splitlines():
        if "CEILING" not in line:
            continue
        match = _CEILING_RE.search(line)
        if match is not None:
            return float(match.group(1))
    raise CeilingError("could not parse ceiling t/s from physics-floor.py stdout")


def parse_membw_read_gbps(stdout: str) -> float:
    match = _MEMBW_RE.search(stdout)
    if match is None:
        raise CeilingError("could not parse GB/s from membw_read output")
    return float(match.group(1))


def find_recent_bench_comparison(
    model: str,
    backend: str,
    ceiling_tps: float,
    scan_root: Path | None = None,
) -> BenchComparison | None:
    root = runs_root() if scan_root is None else scan_root
    if not root.exists():
        return None

    candidates: list[tuple[float, Path, float]] = []
    for path in sorted(root.glob("**/*.json")):
        data = _load_json_object(path)
        if data is None or data.get("schema") != "macmaxx.bench.v1":
            continue
        if data.get("model") != model or data.get("backend") != backend:
            continue
        metrics = data.get("metrics")
        if not isinstance(metrics, dict):
            continue
        measured_tps = _metric_p50(metrics.get("decode_tps"))
        if measured_tps is None:
            continue
        candidates.append((path.stat().st_mtime, path, measured_tps))

    if not candidates:
        return None
    _, path, measured_tps = max(candidates, key=lambda item: item[0])
    percent = measured_tps / ceiling_tps * 100.0
    return BenchComparison(
        path=path,
        measured_tps=measured_tps,
        ceiling_tps=ceiling_tps,
        percent_of_ceiling=percent,
        exceeds_ceiling=measured_tps > ceiling_tps,
    )


def print_ceiling_human(result: CeilingResult) -> str:
    read = result.model_read
    lines = [
        f"model: {read.model}",
        f"backend: {read.backend}",
        f"model_path: {read.path} [banked/located on disk]",
        f"total_gb: {_format_tagged(read.total_gb)}",
        f"hot_gb: {_format_tagged(read.hot_gb)}",
        f"routed_gb: {_format_tagged(read.routed_gb)}",
        f"active_gb: {_format_tagged(read.active_gb)}",
        f"bw: {_format_tagged(result.bandwidth_gbps)}",
        f"ceiling_tps: {_format_tagged(result.ceiling_tps)}",
    ]
    if read.note is not None:
        lines.append(f"note: {read.note}")
    if result.comparison is not None:
        cmp = result.comparison
        lines.append(
            f"measured {cmp.measured_tps:.4f} t/s vs ceiling {cmp.ceiling_tps:.4f} t/s "
            f"({cmp.percent_of_ceiling:.1f}% of ceiling)"
        )
        if cmp.exceeds_ceiling:
            lines.append(
                "WARNING: measured exceeds ceiling — an input is wrong "
                "(bw read-vs-copy? active-gb?)"
            )
    return "\n".join(lines)


def _dense_estimate(
    model: str,
    backend: str,
    location: ModelLocation,
    weight_format: str,
    weight_files: tuple[Path, ...],
    total: TaggedNumber,
    note: str,
) -> ModelReadEstimate:
    return ModelReadEstimate(
        model=model,
        backend=backend,
        path=location.path,
        searched_paths=location.searched_paths,
        weight_format=weight_format,
        weight_files=weight_files,
        total_gb=total,
        hot_gb=TaggedNumber(total.value, "GB", "banked", "measured-from-disk"),
        routed_gb=TaggedNumber(0.0, "GB", "banked", "measured-from-disk"),
        active_gb=TaggedNumber(total.value, "GB", "banked", "measured-from-disk"),
        moe=None,
        note=note,
    )


def _locate_hf_model(model: str, searched: list[Path]) -> ModelLocation | None:
    repo_cache = _hf_hub_root() / f"models--{model.replace('/', '--')}"
    searched.append(repo_cache)
    if not repo_cache.exists():
        return None

    refs_main = repo_cache / "refs" / "main"
    searched.append(refs_main)
    if refs_main.exists():
        snapshot = repo_cache / "snapshots" / refs_main.read_text().strip()
        searched.append(snapshot)
        if snapshot.exists():
            return ModelLocation(snapshot.resolve(), tuple(searched))

    snapshots_root = repo_cache / "snapshots"
    searched.append(snapshots_root)
    if not snapshots_root.exists():
        return None
    snapshots = [path for path in snapshots_root.iterdir() if path.is_dir()]
    if not snapshots:
        return None
    newest = max(snapshots, key=lambda path: path.stat().st_mtime)
    return ModelLocation(newest.resolve(), tuple(searched))


def _hf_hub_root() -> Path:
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        return Path(hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _cache_dir() -> Path:
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home:
        return Path(xdg_cache_home).expanduser() / "macmaxx"
    return Path.home() / ".cache" / "macmaxx"


def _config_moe_metadata(model_dir: Path) -> MoeMetadata | None:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return None
    try:
        data = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    experts = _first_positive_int(
        data,
        (
            "num_experts",
            "n_experts",
            "num_local_experts",
            "moe_num_experts",
            "n_routed_experts",
        ),
    )
    experts_per_tok = _first_positive_int(
        data,
        (
            "num_experts_per_tok",
            "num_experts_per_token",
            "num_selected_experts",
            "moe_top_k",
            "n_experts_per_tok",
            "top_k",
        ),
    )
    if experts is None or experts_per_tok is None:
        return None
    return MoeMetadata(experts=experts, experts_per_tok=experts_per_tok, source=str(config_path))


def _gguf_moe_metadata(weight_files: tuple[Path, ...]) -> MoeMetadata | None:
    gguf_meta_path = resolve_shed_script(GGUF_META_SCRIPT)
    proc = subprocess.run(
        ["python3", str(gguf_meta_path), *[str(path) for path in weight_files]],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip()
        raise CeilingError(f"gguf-meta.py failed: {stderr}")
    match = _GGUF_MOE_RE.search(proc.stdout)
    if match is None:
        return None
    return MoeMetadata(
        experts=int(match.group(1)),
        experts_per_tok=int(match.group(2)),
        source=f"gguf-meta.py: {gguf_meta_path}",
    )


def resolve_shed_script(script_name: str) -> Path:
    env_dir = os.environ.get(SHED_ENV_VAR)
    candidates = [
        (f"${SHED_ENV_VAR}", Path(env_dir) if env_dir else None),
        ("vendored shed/", VENDORED_SHED_DIR),
        ("legacy kingship shed", LEGACY_SHED_DIR),
    ]
    for _label, directory in candidates:
        if directory is None:
            continue
        path = directory / script_name
        if path.is_file():
            return path

    checked = []
    for label, directory in candidates:
        location = str(directory / script_name) if directory is not None else "<unset>"
        checked.append(f"{label}={location}")
    raise CeilingError(
        f"required shed script missing: {script_name}; checked " + ", ".join(checked)
    )


def _first_positive_int(data: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str) and value.isdecimal() and int(value) > 0:
            return int(value)
    return None


def _safetensors_tensor_spans(path: Path) -> list[TensorSpan]:
    with path.open("rb") as handle:
        header_size = _read_u64(handle)
        header = json.loads(_read_exact(handle, header_size))
    if not isinstance(header, dict):
        return []

    spans: list[TensorSpan] = []
    for name, metadata in header.items():
        if name == "__metadata__" or not isinstance(metadata, dict):
            continue
        offsets = _offset_pair(metadata.get("data_offsets"))
        if offsets is None:
            continue
        start, end = offsets
        spans.append(TensorSpan(name=name, byte_size=max(0, end - start)))
    return spans


def _gguf_tensor_spans(path: Path) -> list[TensorSpan]:
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        if _read_exact(handle, 4) != b"GGUF":
            return []
        _read_u32(handle)
        tensor_count = _read_u64(handle)
        metadata_count = _read_u64(handle)
        alignment = 32
        for _ in range(metadata_count):
            key = _read_gguf_string(handle)
            value_type = _read_u32(handle)
            if key == "general.alignment":
                value = _read_simple_gguf_value(handle, value_type)
                if isinstance(value, int) and value > 0:
                    alignment = value
            else:
                _skip_gguf_value(handle, value_type)

        tensor_offsets: list[tuple[str, int]] = []
        for _ in range(tensor_count):
            name = _read_gguf_string(handle)
            dimensions = _read_u32(handle)
            for _ in range(dimensions):
                _read_u64(handle)
            _read_u32(handle)
            offset = _read_u64(handle)
            tensor_offsets.append((name, offset))
        data_start = _align(handle.tell(), alignment)

    sorted_offsets = sorted(tensor_offsets, key=lambda item: item[1])
    spans: list[TensorSpan] = []
    for index, (name, offset) in enumerate(sorted_offsets):
        absolute_start = data_start + offset
        if index + 1 < len(sorted_offsets):
            absolute_end = data_start + sorted_offsets[index + 1][1]
        else:
            absolute_end = file_size
        spans.append(TensorSpan(name=name, byte_size=max(0, absolute_end - absolute_start)))
    return spans


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise CeilingError("unexpected EOF while reading model metadata")
    return data


def _read_u32(handle: BinaryIO) -> int:
    return cast(int, struct.unpack("<I", _read_exact(handle, 4))[0])


def _read_u64(handle: BinaryIO) -> int:
    return cast(int, struct.unpack("<Q", _read_exact(handle, 8))[0])


def _read_gguf_string(handle: BinaryIO) -> str:
    size = _read_u64(handle)
    return _read_exact(handle, size).decode("utf-8", "replace")


def _read_simple_gguf_value(handle: BinaryIO, value_type: int) -> int | float | bool | str | None:
    if value_type == 0:
        return cast(int, struct.unpack("<b", _read_exact(handle, 1))[0])
    if value_type == 1:
        return cast(int, struct.unpack("<B", _read_exact(handle, 1))[0])
    if value_type == 2:
        return cast(int, struct.unpack("<h", _read_exact(handle, 2))[0])
    if value_type == 3:
        return cast(int, struct.unpack("<H", _read_exact(handle, 2))[0])
    if value_type == 4:
        return cast(int, struct.unpack("<i", _read_exact(handle, 4))[0])
    if value_type == 5:
        return cast(int, struct.unpack("<I", _read_exact(handle, 4))[0])
    if value_type == 6:
        return cast(float, struct.unpack("<f", _read_exact(handle, 4))[0])
    if value_type == 7:
        return cast(bool, struct.unpack("<?", _read_exact(handle, 1))[0])
    if value_type == 8:
        return _read_gguf_string(handle)
    if value_type == 10:
        return cast(int, struct.unpack("<q", _read_exact(handle, 8))[0])
    if value_type == 11:
        return cast(int, struct.unpack("<Q", _read_exact(handle, 8))[0])
    if value_type == 12:
        return cast(float, struct.unpack("<d", _read_exact(handle, 8))[0])
    _skip_gguf_value(handle, value_type)
    return None


def _skip_gguf_value(handle: BinaryIO, value_type: int) -> None:
    fixed_sizes = {
        0: 1,
        1: 1,
        2: 2,
        3: 2,
        4: 4,
        5: 4,
        6: 4,
        7: 1,
        10: 8,
        11: 8,
        12: 8,
    }
    fixed_size = fixed_sizes.get(value_type)
    if fixed_size is not None:
        handle.seek(fixed_size, os.SEEK_CUR)
        return
    if value_type == 8:
        handle.seek(_read_u64(handle), os.SEEK_CUR)
        return
    if value_type == 9:
        element_type = _read_u32(handle)
        length = _read_u64(handle)
        for _ in range(length):
            _skip_gguf_value(handle, element_type)
        return
    raise CeilingError(f"unknown GGUF metadata type: {value_type}")


def _align(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _offset_pair(value: Any) -> tuple[int, int] | None:
    if (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], int)
        and isinstance(value[1], int)
    ):
        return value[0], value[1]
    return None


def _load_json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _metric_p50(value: Any) -> float | None:
    if isinstance(value, dict):
        p50 = value.get("p50")
        if isinstance(p50, dict):
            return _coerce_float(p50.get("value"))
        return _coerce_float(p50)
    return _coerce_float(value)


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict):
        return _coerce_float(value.get("value"))
    return None


def _format_tagged(value: TaggedNumber) -> str:
    return f"{value.value:.4f} {value.unit} [{value.trust}/{value.source}]"
