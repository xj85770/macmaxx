import os
from pathlib import Path

import pytest

from macmaxx.backends.mlx import MlxBackend
from macmaxx.bench import run_bench


@pytest.mark.smoke
def test_real_mlx_smoke(tmp_path: Path) -> None:
    model = os.environ.get("MACMAXX_SMOKE_MODEL")
    if model is None:
        pytest.skip("set MACMAXX_SMOKE_MODEL to a cached MLX model path or id")
    result = run_bench(MlxBackend(), model=model, iterations=1, n_predict=4, run_dir=tmp_path)
    assert result.payload["trust"] == "banked"
