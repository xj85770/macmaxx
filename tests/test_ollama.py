import pytest

from macmaxx.backends.base import BackendRunError, BackendUnavailable
from macmaxx.backends.ollama import (
    OLLAMA_TIMEOUT_S,
    OllamaBackend,
    OllamaConnectionError,
    OllamaTimeoutError,
    ollama_generate_timeout_s,
    parse_ollama_generate_response,
)


def test_parse_ollama_generate_response_derives_metrics() -> None:
    sample = parse_ollama_generate_response(
        {
            "model": "llama-test",
            "created_at": "2026-07-09T00:00:00Z",
            "response": "ok",
            "done": True,
            "load_duration": 50_000_000,
            "prompt_eval_count": 20,
            "prompt_eval_duration": 100_000_000,
            "eval_count": 64,
            "eval_duration": 400_000_000,
        },
        n_predict=64,
    )

    assert sample.decode_tps == pytest.approx(160.0)
    assert sample.prefill_tps == pytest.approx(200.0)
    assert sample.ttft_ms == pytest.approx(150.0)
    assert sample.peak_wired_mem_gb is None


def test_parse_ollama_generate_response_rejects_missing_fields() -> None:
    with pytest.raises(BackendRunError):
        parse_ollama_generate_response(
            {
                "load_duration": 50_000_000,
                "prompt_eval_count": 20,
                "prompt_eval_duration": 100_000_000,
                "eval_count": 64,
            },
            n_predict=64,
        )


def test_ollama_available_requires_specified_model(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def fake_request(*args, **kwargs):  # type: ignore[no-untyped-def]
        return {"models": [{"name": "llama-test"}, {"model": "other-test"}]}

    monkeypatch.setattr("macmaxx.backends.ollama._request_json", fake_request)

    assert OllamaBackend().available() is True
    assert OllamaBackend(model="llama-test").available() is True
    assert OllamaBackend(model="missing").available() is False


def test_ollama_run_decode_raises_backend_unavailable_when_server_unreachable(
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    def unreachable(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise OllamaConnectionError("connection refused")

    monkeypatch.setattr("macmaxx.backends.ollama._request_json", unreachable)

    backend = OllamaBackend(model="llama-test")
    assert backend.available() is False
    with pytest.raises(BackendUnavailable) as raised:
        backend.run_decode("llama-test", "hello", 8)
    assert "ollama server not reachable" in str(raised.value)


def test_ollama_run_decode_generate_timeout_is_backend_run_error(
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[str, float]] = []

    def fake_request(url, timeout_s=OLLAMA_TIMEOUT_S, payload=None):  # type: ignore[no-untyped-def]
        del payload
        calls.append((url, timeout_s))
        if url.endswith("/api/tags"):
            return {"models": [{"name": "llama-test"}]}
        raise OllamaTimeoutError("timed out")

    monkeypatch.setattr("macmaxx.backends.ollama._request_json", fake_request)

    backend = OllamaBackend(model="llama-test")
    with pytest.raises(BackendRunError) as raised:
        backend.run_decode("llama-test", "hello", 8)

    message = str(raised.value)
    assert "ollama generate timed out after 300s" in message
    assert "not reachable" not in message
    assert calls == [
        ("http://localhost:11434/api/tags", OLLAMA_TIMEOUT_S),
        ("http://localhost:11434/api/generate", ollama_generate_timeout_s(8)),
    ]
