from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class BenchSample:
    decode_tps: float
    prefill_tps: float
    ttft_ms: float
    peak_wired_mem_gb: float | None
    n_predict: int
    ok: bool
    err: str


class BackendUnavailable(RuntimeError):
    def __init__(self, backend_name: str, install_hint: str) -> None:
        self.backend_name = backend_name
        self.install_hint = install_hint
        super().__init__(f"{backend_name} unavailable: {install_hint}")


class BackendRunError(RuntimeError):
    pass


class Backend(Protocol):
    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def install_hint(self) -> str:
        raise NotImplementedError

    def available(self) -> bool:
        raise NotImplementedError

    def run_decode(self, model: str, prompt: str, n_predict: int) -> BenchSample:
        raise NotImplementedError


def ensure_backend_available(backend: Backend) -> None:
    if not backend.available():
        raise BackendUnavailable(backend.name, backend.install_hint)
