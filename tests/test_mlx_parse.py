import pytest

from macmaxx.backends.base import BackendRunError
from macmaxx.backends.mlx import parse_mlx_verbose_metrics


def test_parse_mlx_verbose_metrics_m5_sample() -> None:
    text = """Prompt: 14 tokens, 374.859 tokens-per-sec
Generation: 12 tokens, 706.445 tokens-per-sec
Peak memory: 0.403 GB
"""

    metrics = parse_mlx_verbose_metrics(text)

    assert metrics.prefill_tps == 374.859
    assert metrics.decode_tps == 706.445
    assert metrics.peak_wired_mem_gb == 0.403


def test_parse_mlx_verbose_metrics_rejects_zero_prefill() -> None:
    text = """Prompt: 14 tokens, 0.000 tokens-per-sec
Generation: 12 tokens, 706.445 tokens-per-sec
Peak memory: 0.403 GB
"""

    with pytest.raises(BackendRunError, match="cannot derive ttft_ms"):
        parse_mlx_verbose_metrics(text)
