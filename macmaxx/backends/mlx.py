from __future__ import annotations

import importlib
import importlib.util
import re
import shutil
import subprocess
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
_PEAK_MEMORY_RE = re.compile(
    r"Peak memory:\s*(?P<gb>[0-9]+(?:\.[0-9]+)?)\s*GB",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MlxVerboseMetrics:
    prompt_tokens: int
    prefill_tps: float
    generation_tokens: int
    decode_tps: float
    ttft_ms: float
    peak_wired_mem_gb: float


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
        completed = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=None,
            check=False,
        )

        output = f"{completed.stdout}\n{completed.stderr}"
        if completed.returncode != 0:
            tail = _tail(output)
            raise BackendRunError(
                "mlx_lm.generate failed; ensure the cached model is MLX-compatible and Metal is "
                f"available. tail={tail}"
            )

        metrics = parse_mlx_verbose_metrics(output)

        return BenchSample(
            decode_tps=metrics.decode_tps,
            prefill_tps=metrics.prefill_tps,
            ttft_ms=metrics.ttft_ms,
            peak_wired_mem_gb=metrics.peak_wired_mem_gb,
            n_predict=n_predict,
            ok=True,
            err="",
        )

    def count_prompt_tokens(self, model: str, prompt: str) -> int:
        try:
            tokenizer_utils = importlib.import_module("mlx_lm.tokenizer_utils")
        except ImportError as exc:
            raise BackendRunError("mlx tokenizer unavailable; install mlx-lm") from exc

        load_tokenizer = getattr(tokenizer_utils, "load_tokenizer", None)
        if not callable(load_tokenizer):
            raise BackendRunError("mlx_lm.tokenizer_utils.load_tokenizer is unavailable")
        tokenizer = load_tokenizer(model)
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            raise BackendRunError("mlx tokenizer does not expose encode()")
        encoded = encode(prompt)
        try:
            token_count = len(encoded)
        except TypeError as exc:
            raise BackendRunError("mlx tokenizer returned an unsized token sequence") from exc
        if token_count <= 0:
            raise BackendRunError("mlx tokenizer returned no prompt tokens")
        return token_count


def parse_mlx_verbose_metrics(output: str) -> MlxVerboseMetrics:
    prompt_match = _PROMPT_RE.search(output)
    gen_match = _GEN_RE.search(output)
    peak_match = _PEAK_MEMORY_RE.search(output)
    if prompt_match is None or gen_match is None:
        raise BackendRunError(
            f"could not parse MLX throughput metrics from --verbose output tail={_tail(output)}"
        )
    if peak_match is None:
        raise BackendRunError(
            f"could not parse MLX peak memory from --verbose output tail={_tail(output)}"
        )

    prompt_tokens = int(prompt_match.group("tokens"))
    prefill_tps = float(prompt_match.group("tps"))
    generation_tokens = int(gen_match.group("tokens"))
    decode_tps = float(gen_match.group("tps"))
    peak_wired_mem_gb = float(peak_match.group("gb"))
    if prefill_tps <= 0:
        raise BackendRunError(
            "MLX verbose prefill_tps was zero; cannot derive ttft_ms as "
            "prompt_tokens/prefill_tps"
        )
    if decode_tps <= 0:
        raise BackendRunError("MLX verbose decode_tps was zero")

    return MlxVerboseMetrics(
        prompt_tokens=prompt_tokens,
        prefill_tps=prefill_tps,
        generation_tokens=generation_tokens,
        decode_tps=decode_tps,
        ttft_ms=(prompt_tokens / prefill_tps) * 1000.0,
        peak_wired_mem_gb=peak_wired_mem_gb,
    )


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
