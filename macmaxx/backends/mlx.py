from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from macmaxx.backends.base import BackendRunError, BackendUnavailable, BenchSample

_PROMPT_RE = re.compile(
    r"Prompt:\s*(?P<tokens>\d+)\s+tokens?,\s*(?P<tps>[0-9]+(?:\.[0-9]+)?)\s+tokens-per-sec",
    re.IGNORECASE,
)
_GEN_RE = re.compile(
    r"Generation:\s*(?P<tokens>\d+)\s+tokens?,\s*(?P<tps>[0-9]+(?:\.[0-9]+)?)\s+tokens-per-sec",
    re.IGNORECASE,
)
_VM_PAGE_RE = re.compile(r"page size of (?P<size>\d+) bytes")
_VM_WIRED_RE = re.compile(r"Pages wired down:\s*(?P<pages>\d+)\.")


@dataclass(frozen=True)
class MlxBackend:
    name: str = "mlx"
    executable: str = "mlx_lm.generate"
    install_hint: str = (
        "install mlx-lm and ensure mlx_lm.generate is on PATH; do not fall back to another backend"
    )

    def available(self) -> bool:
        has_cli = shutil.which(self.executable) is not None
        has_module = importlib.util.find_spec("mlx_lm") is not None
        return has_cli or has_module

    def run_decode(self, model: str, prompt: str, n_predict: int) -> BenchSample:
        executable = shutil.which(self.executable)
        if executable is None:
            raise BackendUnavailable(self.name, self.install_hint)
        if n_predict <= 0:
            raise BackendRunError("n_predict must be greater than 0")
        if not _model_is_cached_or_local(model):
            raise BackendUnavailable(
                self.name,
                f"model is not local/cached: {model}; "
                "pass a local path or pre-cache it before running",
            )

        baseline_wired = _read_wired_gb()
        if baseline_wired is None:
            raise BackendRunError("unable to measure wired memory with vm_stat")

        wired_samples: list[float] = [baseline_wired]
        stop = threading.Event()
        sampler = threading.Thread(
            target=_sample_wired_memory,
            args=(stop, wired_samples),
            daemon=True,
        )

        cmd = [
            executable,
            "--model",
            model,
            "--prompt",
            prompt,
            "--max-tokens",
            str(n_predict),
            "--temp",
            "0",
            "--seed",
            "0",
            "--verbose",
            "True",
        ]
        start = time.monotonic()
        sampler.start()
        try:
            completed = subprocess.run(
                cmd,
                text=True,
                capture_output=True,
                timeout=None,
                check=False,
            )
        finally:
            stop.set()
            sampler.join(timeout=1.0)
        elapsed_ms = (time.monotonic() - start) * 1000.0

        output = f"{completed.stdout}\n{completed.stderr}"
        if completed.returncode != 0:
            tail = _tail(output)
            raise BackendRunError(
                "mlx_lm.generate failed; ensure the cached model is MLX-compatible and Metal is "
                f"available. tail={tail}"
            )

        prompt_match = _PROMPT_RE.search(output)
        gen_match = _GEN_RE.search(output)
        if prompt_match is None or gen_match is None:
            raise BackendRunError(
                f"could not parse MLX throughput metrics from output tail={_tail(output)}"
            )

        prompt_tokens = int(prompt_match.group("tokens"))
        prefill_tps = float(prompt_match.group("tps"))
        decode_tps = float(gen_match.group("tps"))
        ttft_ms = (prompt_tokens / prefill_tps) * 1000.0 if prefill_tps > 0 else elapsed_ms
        peak_wired_mem_gb = max(0.0, max(wired_samples) - baseline_wired)

        return BenchSample(
            decode_tps=decode_tps,
            prefill_tps=prefill_tps,
            ttft_ms=ttft_ms,
            peak_wired_mem_gb=peak_wired_mem_gb,
            n_predict=n_predict,
            ok=True,
            err="",
        )


def _sample_wired_memory(stop: threading.Event, samples: list[float]) -> None:
    while not stop.is_set():
        wired_gb = _read_wired_gb()
        if wired_gb is not None:
            samples.append(wired_gb)
        stop.wait(0.1)


def _read_wired_gb() -> float | None:
    try:
        completed = subprocess.run(
            ["vm_stat"],
            text=True,
            capture_output=True,
            timeout=2,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    page_match = _VM_PAGE_RE.search(completed.stdout)
    wired_match = _VM_WIRED_RE.search(completed.stdout)
    if page_match is None or wired_match is None:
        return None
    page_size = int(page_match.group("size"))
    wired_pages = int(wired_match.group("pages"))
    return (page_size * wired_pages) / (1024**3)


def _model_is_cached_or_local(model: str) -> bool:
    model_path = Path(model).expanduser()
    if model_path.exists():
        return True

    model_parts = model.split("/")
    if len(model_parts) == 2:
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        hf_model_dir = hf_cache / f"models--{model_parts[0]}--{model_parts[1]}"
        if any(hf_model_dir.glob("snapshots/*")):
            return True

    for root in (Path.home() / "models", Path.home() / ".cache" / "mlx"):
        if (root / model).expanduser().exists():
            return True

    return False


def _tail(text: str, limit: int = 800) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[-limit:]
