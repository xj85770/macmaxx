# macmaxx

`macmaxx` is an M5-Mac-native local LLM inference benchmark and leaderboard CLI. Iteration 1 is MLX-first: it detects this Mac, runs median-of-N decode benchmarks for cached MLX models, and builds a markdown leaderboard from run JSON under `/Users/kingme/vault/runs/`.

## Install

From a clean clone:

```sh
python -m pip install -e .
```

## Iteration-1 Commands

```sh
macmaxx hardware --json
```

Example shape:

```json
{
  "chip": {"value": "Apple M5 Max", "source": "measured", "trust": "banked"},
  "ram_gb": {"value": 128.0, "source": "measured", "trust": "banked", "unit": "GB"},
  "memory_bandwidth_gbps": {
    "value": null,
    "source": "projected",
    "trust": "projected",
    "unit": "GB/s",
    "note": "spec-sheet placeholder; iter2 gate: membw_read"
  }
}
```

```sh
macmaxx bench --model /path/to/cached-mlx-model --backend mlx -n 3 --json
```

This runs one warmup plus `3 [banked]` timed iterations. It refuses to download a model implicitly; pass a local model path or a Hugging Face model id that is already present in `~/.cache/huggingface/hub`.

```sh
macmaxx board
```

This scans `/Users/kingme/vault/runs/**/*.json`, skips foreign JSON without a recognizable tokens-per-second field, writes `/Users/kingme/vault/runs/macmaxx/leaderboard.md`, and prints the same markdown.

## Honesty Model

Every load-bearing number printed by `macmaxx` is tagged:

- `banked`: measured by this run or by an existing run artifact.
- `projected`: an estimate or placeholder with the gate named.

Iteration 1 does not call the shed scripts. Memory bandwidth is explicitly projected until iteration 2 wires `membw_read`. Peak memory is reported as peak wired unified memory, never VRAM.
