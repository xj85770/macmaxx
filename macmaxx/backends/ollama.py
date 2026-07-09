from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from macmaxx.backends.base import BackendRunError, BackendUnavailable, BenchSample

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT_S = 3.0
OLLAMA_GENERATE_TIMEOUT_FLOOR_S = 300.0
OLLAMA_GENERATE_TIMEOUT_PER_TOKEN_S = 2.0
OLLAMA_UNREACHABLE_HINT = "ollama server not reachable \u2014 run `ollama serve`"


class OllamaConnectionError(RuntimeError):
    pass


class OllamaTimeoutError(RuntimeError):
    pass


@dataclass(frozen=True)
class OllamaBackend:
    model: str | None = None
    base_url: str = OLLAMA_BASE_URL
    timeout_s: float = OLLAMA_TIMEOUT_S
    name: str = "ollama"
    install_hint: str = OLLAMA_UNREACHABLE_HINT

    def available(self) -> bool:
        try:
            model_names = fetch_ollama_model_names(self.base_url, self.timeout_s)
        except (
            BackendRunError,
            OllamaConnectionError,
            OllamaTimeoutError,
            OSError,
            urllib.error.URLError,
        ):
            return False
        if self.model is None:
            return True
        return self.model in model_names

    def run_decode(self, model: str, prompt: str, n_predict: int) -> BenchSample:
        if n_predict <= 0:
            raise BackendRunError("n_predict must be greater than 0")

        try:
            model_names = fetch_ollama_model_names(self.base_url, self.timeout_s)
        except (OllamaConnectionError, OllamaTimeoutError, OSError, urllib.error.URLError) as exc:
            raise BackendUnavailable(self.name, OLLAMA_UNREACHABLE_HINT) from exc

        if model not in model_names:
            raise BackendUnavailable(
                self.name,
                f"ollama model not available: {model}; run `ollama pull {model}`",
            )

        generate_timeout_s = ollama_generate_timeout_s(n_predict)
        try:
            data = _request_json(
                f"{self.base_url}/api/generate",
                timeout_s=generate_timeout_s,
                payload={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": n_predict},
                },
            )
        except OllamaTimeoutError as exc:
            raise BackendRunError(
                f"ollama generate timed out after {_format_seconds(generate_timeout_s)}s"
            ) from exc
        except OllamaConnectionError as exc:
            raise BackendUnavailable(self.name, OLLAMA_UNREACHABLE_HINT) from exc

        return parse_ollama_generate_response(data, n_predict)


def fetch_ollama_model_names(
    base_url: str = OLLAMA_BASE_URL,
    timeout_s: float = OLLAMA_TIMEOUT_S,
) -> set[str]:
    data = _request_json(f"{base_url}/api/tags", timeout_s=timeout_s)
    models = data.get("models")
    if not isinstance(models, list):
        raise BackendRunError("Ollama /api/tags missing models list")

    names: set[str] = set()
    for item in models:
        if not isinstance(item, dict):
            continue
        for key in ("name", "model"):
            value = item.get(key)
            if isinstance(value, str) and value:
                names.add(value)
    return names


def ollama_generate_timeout_s(n_predict: int) -> float:
    return max(
        OLLAMA_GENERATE_TIMEOUT_FLOOR_S,
        float(n_predict) * OLLAMA_GENERATE_TIMEOUT_PER_TOKEN_S,
    )


def parse_ollama_generate_response(data: dict[str, Any], n_predict: int) -> BenchSample:
    eval_count = _required_positive_number(data, "eval_count")
    eval_duration = _required_positive_number(data, "eval_duration")
    prompt_eval_count = _required_positive_number(data, "prompt_eval_count")
    prompt_eval_duration = _required_positive_number(data, "prompt_eval_duration")
    load_duration = _required_non_negative_number(data, "load_duration")

    return BenchSample(
        decode_tps=eval_count / (eval_duration / 1_000_000_000.0),
        prefill_tps=prompt_eval_count / (prompt_eval_duration / 1_000_000_000.0),
        ttft_ms=(load_duration + prompt_eval_duration) / 1_000_000.0,
        peak_wired_mem_gb=None,
        n_predict=n_predict,
        ok=True,
        err="",
    )


def _request_json(
    url: str,
    timeout_s: float = OLLAMA_TIMEOUT_S,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    request_data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        method = "POST"

    request = urllib.request.Request(url, data=request_data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
    except urllib.error.URLError as exc:
        if _is_timeout_exception(exc):
            raise OllamaTimeoutError(str(exc)) from exc
        raise OllamaConnectionError(str(exc)) from exc
    except OSError as exc:
        if _is_timeout_exception(exc):
            raise OllamaTimeoutError(str(exc)) from exc
        raise OllamaConnectionError(str(exc)) from exc

    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BackendRunError(f"Ollama returned invalid JSON from {url}") from exc

    if not isinstance(decoded, dict):
        raise BackendRunError(f"Ollama returned non-object JSON from {url}")
    return decoded


def _required_positive_number(data: dict[str, Any], key: str) -> float:
    value = _required_number(data, key)
    if value <= 0:
        raise BackendRunError(f"Ollama /api/generate field must be greater than zero: {key}")
    return value


def _required_non_negative_number(data: dict[str, Any], key: str) -> float:
    value = _required_number(data, key)
    if value < 0:
        raise BackendRunError(f"Ollama /api/generate field must be non-negative: {key}")
    return value


def _required_number(data: dict[str, Any], key: str) -> float:
    if key not in data:
        raise BackendRunError(f"Ollama /api/generate missing field: {key}")
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BackendRunError(f"Ollama /api/generate field is not numeric: {key}")
    return float(value)


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, BaseException):
            return _is_timeout_exception(reason)
        return "timed out" in str(reason).lower()
    return "timed out" in str(exc).lower()


def _format_seconds(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.1f}"
