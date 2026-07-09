import pytest

from macmaxx.backends.base import BackendUnavailable, BenchSample, ensure_backend_available


class UnavailableBackend:
    name = "missing"
    install_hint = "install missing"

    def available(self) -> bool:
        return False

    def run_decode(self, model: str, prompt: str, n_predict: int) -> BenchSample:
        raise AssertionError("should not run")


def test_no_silent_fallback_raises_backend_unavailable() -> None:
    with pytest.raises(BackendUnavailable) as raised:
        ensure_backend_available(UnavailableBackend())
    assert "install missing" in str(raised.value)
