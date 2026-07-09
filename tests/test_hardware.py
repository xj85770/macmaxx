from macmaxx.hardware import parse_system_profiler


def test_parse_system_profiler_m5_core_labels() -> None:
    profile = parse_system_profiler(
        """
        Hardware:

            Hardware Overview:

              Model Name: MacBook Pro
              Model Identifier: Mac17,6
              Chip: Apple M5 Max
              Total Number of Cores: 18 (6 Super and 12 Performance)
              Memory: 128 GB
        """
    )

    assert profile.chip.value == "Apple M5 Max"
    assert profile.model.value == "MacBook Pro (Mac17,6)"
    assert profile.ram_gb.value == 128.0
    assert profile.performance_cores.value == 12
    assert profile.efficiency_cores.value == 6
    assert profile.efficiency_cores.note == "system_profiler labels these cores as Super"
    assert profile.memory_bandwidth_gbps.source == "projected"


def test_parse_system_profiler_tags_detection_failure_as_suspect() -> None:
    profile = parse_system_profiler("")

    assert profile.chip.value == "unknown"
    assert profile.chip.source == "detection failed"
    assert profile.chip.trust == "suspect"
    assert profile.ram_gb.value == 0.0
    assert profile.ram_gb.source == "detection failed"
    assert profile.ram_gb.trust == "suspect"
