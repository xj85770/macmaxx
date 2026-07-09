import json
from pathlib import Path

import macmaxx.kvsweep as kvsweep
from macmaxx.backends.base import BackendRunError, BenchSample
from macmaxx.kvsweep import (
    COLD_PREFILL_TAG,
    PROJECTED_WARM_NOTE,
    SERVER_PREFILL_TAG,
    build_varied_word_filler,
    run_kv_sweep,
)


class MockBackend:
    install_hint = "mock backend is test-only"

    def __init__(self, samples: list[BenchSample | Exception], name: str = "mlx") -> None:
        self.name = name
        self.samples = samples
        self.index = 0
        self.prompt_lengths: list[int] = []
        self.prompts: list[str] = []

    def available(self) -> bool:
        return True

    def run_decode(self, model: str, prompt: str, n_predict: int) -> BenchSample:
        del model
        self.prompt_lengths.append(len(prompt.split()))
        self.prompts.append(prompt)
        next_result = self.samples[self.index]
        self.index += 1
        if isinstance(next_result, Exception):
            raise next_result
        return BenchSample(
            decode_tps=next_result.decode_tps,
            prefill_tps=next_result.prefill_tps,
            ttft_ms=next_result.ttft_ms,
            peak_wired_mem_gb=next_result.peak_wired_mem_gb,
            n_predict=n_predict,
            ok=next_result.ok,
            err=next_result.err,
        )


class TokenizingMockBackend(MockBackend):
    def count_prompt_tokens(self, model: str, prompt: str) -> int:
        del model
        return len(prompt.split()) + 7


def test_varied_word_filler_is_not_single_repeated_token_and_scales() -> None:
    short_words = build_varied_word_filler(128, seed=7).split()
    long_words = build_varied_word_filler(512, seed=7).split()

    assert len(short_words) == 128
    assert len(long_words) == 512
    assert len(set(short_words)) > 100
    assert len(set(long_words)) > len(set(short_words))
    assert len(set(long_words)) > 200
    assert max(long_words.count(word) for word in set(long_words)) < 4


def test_run_kv_sweep_aggregates_curve_and_carries_honesty_tags(tmp_path: Path) -> None:
    backend = MockBackend(
        [
            _sample(prefill_tps=100.0, ttft_ms=10.0, decode_tps=40.0),
            _sample(prefill_tps=80.0, ttft_ms=12.0, decode_tps=20.0),
            _sample(prefill_tps=50.0, ttft_ms=30.0, decode_tps=16.0),
            _sample(prefill_tps=30.0, ttft_ms=50.0, decode_tps=8.0),
        ]
    )

    result = run_kv_sweep(
        backend=backend,
        model="mock-model",
        levels=(64, 128),
        iterations=2,
        n_predict=2,
        run_dir=tmp_path,
        epoch=123,
    )

    assert result.path == tmp_path / "kvsweep-mock-model-mlx-123.json"
    assert result.path.exists()
    payload = json.loads(result.path.read_text())
    assert payload["trust"] == "projected"
    assert payload["honesty"]["projected_warm_note"] == PROJECTED_WARM_NOTE
    assert "cache-warm speed is NOT measured" in payload["honesty"]["measured_tps_note"]

    first, second = payload["points"]
    assert first["status"] == "ok"
    assert first["prefill_tps"]["value"] == 90.0
    assert first["ttft_ms"]["value"] == 11.0
    assert first["ttft_ms"]["trust"] == "projected"
    assert first["samples"][0]["ttft_ms"]["trust"] == "projected"
    assert first["decode_tps"]["value"] == 30.0
    assert first["honesty"]["prefill_tag"] == COLD_PREFILL_TAG
    assert first["prefill_tps"]["source"].endswith("varied-word bank")
    assert second["prefill_tps_vs_first"]["value"] == (40.0 / 90.0)
    assert second["ttft_ms_vs_first"]["value"] == (40.0 / 11.0)
    assert second["decode_tps_vs_first"]["value"] == (12.0 / 30.0)
    assert backend.prompt_lengths == [64, 64, 128, 128]


def test_run_kv_sweep_varies_server_prompts_and_marks_cache_suspect(tmp_path: Path) -> None:
    backend = MockBackend(
        [
            _sample(prefill_tps=100.0, ttft_ms=10.0, decode_tps=40.0),
            _sample(prefill_tps=80.0, ttft_ms=12.0, decode_tps=20.0),
        ],
        name="ollama",
    )

    result = run_kv_sweep(
        backend=backend,
        model="mock-model",
        levels=(64,),
        iterations=2,
        n_predict=2,
        run_dir=tmp_path,
        epoch=789,
    )

    point = result.payload["points"][0]
    assert result.payload["trust"] == "projected"
    assert backend.prompt_lengths == [64, 64]
    assert len(set(backend.prompts)) == 2
    assert result.payload["honesty"]["cold_prefill_tag"] == SERVER_PREFILL_TAG
    assert point["honesty"]["prefill_tag"] == SERVER_PREFILL_TAG
    assert "warm-prefill [cache-suspect]" in point["prefill_tps"]["source"]
    assert point["ttft_ms"]["trust"] == "banked"
    assert point["ctx_tokens_approx"]["trust"] == "projected"
    assert point["ctx_tokens_approx"]["unit"] == "tokens (word-count proxy)"
    assert "exact token count via tokenizer" in point["ctx_tokens_approx"]["source"]


def test_run_kv_sweep_uses_backend_tokenizer_when_available(tmp_path: Path) -> None:
    backend = TokenizingMockBackend(
        [_sample(prefill_tps=100.0, ttft_ms=10.0, decode_tps=40.0)],
        name="custom",
    )

    result = run_kv_sweep(
        backend=backend,
        model="mock-model",
        levels=(64,),
        iterations=1,
        n_predict=2,
        run_dir=tmp_path,
        epoch=790,
    )

    point = result.payload["points"][0]
    assert result.payload["trust"] == "banked"
    assert point["ctx_tokens_approx"]["value"] == 71
    assert point["ctx_tokens_approx"]["unit"] == "tokens"
    assert point["ctx_tokens_approx"]["trust"] == "banked"
    assert result.payload["config"]["context_token_method"]["trust"] == "banked"


def test_run_kv_sweep_uses_mlx_utils_tokenizer_for_local_model(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "snapshot"
    model_dir.mkdir()
    seen_paths: list[Path] = []

    class FakeTokenizer:
        def encode(self, prompt: str) -> list[int]:
            return list(range(len(prompt.split()) + 7))

    def load_tokenizer(model_path: Path) -> FakeTokenizer:
        seen_paths.append(model_path)
        return FakeTokenizer()

    monkeypatch.setattr(kvsweep, "_load_mlx_tokenizer", load_tokenizer)
    backend = MockBackend([_sample(prefill_tps=100.0, ttft_ms=10.0, decode_tps=40.0)])

    result = run_kv_sweep(
        backend=backend,
        model=str(model_dir),
        levels=(64,),
        iterations=1,
        n_predict=2,
        run_dir=tmp_path,
        epoch=791,
    )

    point = result.payload["points"][0]
    assert result.payload["trust"] == "projected"
    assert seen_paths
    assert set(seen_paths) == {model_dir.resolve()}
    assert point["ctx_tokens_approx"]["value"] == 71
    assert point["ctx_tokens_approx"]["unit"] == "tokens"
    assert point["ctx_tokens_approx"]["trust"] == "banked"
    assert point["ttft_ms"]["trust"] == "projected"
    assert result.payload["config"]["context_token_method"]["trust"] == "banked"


def test_run_kv_sweep_falls_back_when_mlx_tokenizer_fails(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "snapshot"
    model_dir.mkdir()

    def load_tokenizer(model_path: Path) -> None:
        del model_path
        raise RuntimeError("tokenizer failed")

    monkeypatch.setattr(kvsweep, "_load_mlx_tokenizer", load_tokenizer)
    backend = MockBackend([_sample(prefill_tps=100.0, ttft_ms=10.0, decode_tps=40.0)])

    result = run_kv_sweep(
        backend=backend,
        model=str(model_dir),
        levels=(64,),
        iterations=1,
        n_predict=2,
        run_dir=tmp_path,
        epoch=792,
    )

    point = result.payload["points"][0]
    assert result.payload["trust"] == "projected"
    assert point["status"] == "ok"
    assert point["ctx_tokens_approx"]["value"] == 64
    assert point["ctx_tokens_approx"]["unit"] == "tokens (word-count proxy)"
    assert point["ctx_tokens_approx"]["trust"] == "projected"
    assert "exact token count via tokenizer" in point["ctx_tokens_approx"]["source"]
    assert result.payload["config"]["context_token_method"]["trust"] == "projected"


def test_run_kv_sweep_records_level_errors(tmp_path: Path) -> None:
    backend = MockBackend(
        [
            _sample(prefill_tps=100.0, ttft_ms=10.0, decode_tps=40.0),
            BackendRunError("level failed"),
        ]
    )

    result = run_kv_sweep(
        backend=backend,
        model="mock-model",
        levels=(32, 64),
        iterations=1,
        n_predict=2,
        run_dir=tmp_path,
        epoch=456,
    )

    first, second = result.payload["points"]
    assert result.payload["trust"] == "projected"
    assert first["status"] == "ok"
    assert second["status"] == "error"
    assert second["error"]["message"] == "level failed"
    assert second["prefill_tps"]["value"] is None
    assert second["honesty"]["prefill_tag"] == COLD_PREFILL_TAG
    assert second["prefill_tps_vs_first"]["value"] is None


def _sample(prefill_tps: float, ttft_ms: float, decode_tps: float) -> BenchSample:
    return BenchSample(
        decode_tps=decode_tps,
        prefill_tps=prefill_tps,
        ttft_ms=ttft_ms,
        peak_wired_mem_gb=1.0,
        n_predict=2,
        ok=True,
        err="",
    )
