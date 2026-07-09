from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass
from typing import Literal

from macmaxx.trust import Trust

SourceTag = Literal["measured", "projected", "detection failed"]
TrustTag = Trust
DETECTION_FAILED_SOURCE: SourceTag = "detection failed"
MEASURED_SOURCE: SourceTag = "measured"


@dataclass(frozen=True)
class TaggedValue[T]:
    value: T
    source: SourceTag
    trust: TrustTag
    unit: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class HardwareProfile:
    chip: TaggedValue[str]
    model: TaggedValue[str]
    ram_gb: TaggedValue[float]
    performance_cores: TaggedValue[int]
    efficiency_cores: TaggedValue[int]
    memory_bandwidth_gbps: TaggedValue[float | None]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def box_label(self) -> str:
        return f"{self.model.value} / {self.chip.value}"


def detect_hardware() -> HardwareProfile:
    text = _run_system_profiler()
    return parse_system_profiler(text)


def parse_system_profiler(text: str) -> HardwareProfile:
    raw_chip = _extract_value(text, "Chip")
    raw_model_name = _extract_value(text, "Model Name")
    raw_memory = _extract_value(text, "Memory")
    chip = raw_chip or "unknown"
    model_name = raw_model_name or "unknown"
    model_identifier = _extract_value(text, "Model Identifier")
    model = f"{model_name} ({model_identifier})" if model_identifier else model_name
    ram_gb = _parse_memory_gb(raw_memory)
    core_line = _extract_value(text, "Total Number of Cores")
    performance_cores, efficiency_cores, efficiency_note = _parse_core_counts(core_line)
    chip_failed = raw_chip is None
    model_failed = raw_model_name is None
    ram_failed = raw_memory is None or ram_gb <= 0
    cores_failed = core_line is None

    return HardwareProfile(
        chip=_detected_value(chip, chip_failed),
        model=_detected_value(model, model_failed),
        ram_gb=_detected_value(ram_gb, ram_failed, unit="GB"),
        performance_cores=_detected_value(performance_cores, cores_failed, unit="cores"),
        efficiency_cores=TaggedValue(
            efficiency_cores,
            DETECTION_FAILED_SOURCE if cores_failed else MEASURED_SOURCE,
            "suspect" if cores_failed else "banked",
            unit="cores",
            note=efficiency_note,
        ),
        memory_bandwidth_gbps=TaggedValue(
            None,
            "projected",
            "projected",
            unit="GB/s",
            note="spec-sheet placeholder; iter2 gate: membw_read",
        ),
    )


def _detected_value[T](value: T, failed: bool, unit: str | None = None) -> TaggedValue[T]:
    return TaggedValue(
        value,
        DETECTION_FAILED_SOURCE if failed else MEASURED_SOURCE,
        "suspect" if failed else "banked",
        unit=unit,
    )


def _run_system_profiler() -> str:
    completed = subprocess.run(
        ["system_profiler", "SPHardwareDataType"],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    if completed.stdout.strip():
        return completed.stdout
    return completed.stderr


def _extract_value(text: str, label: str) -> str | None:
    pattern = re.compile(rf"^\s*{re.escape(label)}:\s*(?P<value>.+?)\s*$", re.MULTILINE)
    match = pattern.search(text)
    if match is None:
        return None
    return match.group("value")


def _parse_memory_gb(raw: str | None) -> float:
    if raw is None:
        return 0.0
    match = re.search(r"(?P<amount>[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>TB|GB|MB)", raw, re.I)
    if match is None:
        return 0.0
    amount = float(match.group("amount"))
    unit = match.group("unit").upper()
    if unit == "TB":
        return amount * 1024.0
    if unit == "MB":
        return amount / 1024.0
    return amount


def _parse_core_counts(raw: str | None) -> tuple[int, int, str | None]:
    if raw is None:
        return 0, 0, "system_profiler did not list core topology"
    detail_match = re.search(r"\((?P<detail>[^)]+)\)", raw)
    if detail_match is None:
        total_match = re.search(r"(?P<total>\d+)", raw)
        total = int(total_match.group("total")) if total_match else 0
        return total, 0, "system_profiler listed total cores only"

    performance = 0
    efficiency = 0
    efficiency_note: str | None = None
    detail = detail_match.group("detail")
    for count_text, label in re.findall(r"(?P<count>\d+)\s+(?P<label>[A-Za-z]+)", detail):
        count = int(count_text)
        lowered = label.lower()
        if lowered.startswith("perf"):
            performance += count
        elif lowered.startswith("eff"):
            efficiency += count
        elif lowered.startswith("super"):
            efficiency += count
            efficiency_note = "system_profiler labels these cores as Super"
    return performance, efficiency, efficiency_note
