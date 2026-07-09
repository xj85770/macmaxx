# macmaxx

`macmaxx` is a Python 3.12+ CLI for local Mac LLM benchmarking, ceiling estimates,
leaderboards, SSD-streaming estimates, and projected token-cost comparisons.

## Install

From a clean clone:

```sh
python3 -m venv .venv && source .venv/bin/activate && pip install -e .
```

Or run without installing, from the repo root:

```sh
python3 -m macmaxx <cmd>
```

## Commands

Each command also works as `python3 -m macmaxx ...` from the repo root.

```sh
macmaxx hardware --json
```

Detect this Mac and print tagged hardware facts.

```sh
macmaxx bench --model /path/to/cached-mlx-model --backend mlx -n 3 --n-predict 64 --json
```

Run a local decode benchmark. Pass a local model path or an already-cached model id;
`macmaxx` does not download models implicitly.

```sh
macmaxx ceiling --model /path/to/cached-mlx-model --backend mlx --bw 287 --bw-path cpu --json
```

Compute a memory-bound decode ceiling from model size plus supplied or measured
bandwidth. The needed shed scripts are vendored, so this works out-of-the-box;
set `$MACMAXX_SHED_DIR` to override them.

```sh
macmaxx kv-sweep --model /path/to/cached-mlx-model --backend mlx --levels 512,2000,6000 -n 2 --json
```

Run a context-length degradation sweep.

```sh
macmaxx board --json
```

Scan the runs directory and build the markdown leaderboard.

```sh
macmaxx sstream --model /path/to/cached-mlx-model --backend mlx --ram-gb 96 --nvme-bw 6 --json
```

Estimate SSD-streamed inference limits from model size, RAM budget, and NVMe
bandwidth. The physics-floor helper is vendored, so no external shed checkout is
required; set `$MACMAXX_SHED_DIR` to override it.

```sh
macmaxx econ --model /path/to/cached-mlx-model --backend mlx --power-w 45 --kwh-cost 0.20 --json
```

Compare projected local energy-only token cost against editable cloud reference
rates using the latest matching `macmaxx bench` result.

```sh
macmaxx skill print
```

Print the agent `SKILL.md`. `macmaxx skill install --dir /path/to/skills` writes
the same skill into a skills directory.

## Vendored

`shed/` contains `physics-floor.py`, `gguf-meta.py`, and `membw_read.c` vendored
from the kingship instrument shed.

## Honesty Model

Every load-bearing number is tagged:

- `banked`: measured by macmaxx or by a local filesystem scan.
- `projected`: derived from assumptions or fallback models.
- `foreign-unverified`: imported JSON with recognizable throughput but no
  macmaxx provenance.
- `reference`: reference data such as editable cloud list-price rows; verify it
  before relying on it.
- `user-supplied`: a value supplied explicitly by the operator.
- `suspect`: present but not reliable enough for a banked claim.

Do not treat projected, reference, foreign-unverified, user-supplied, or suspect
values as measured local results.

## 790 NVMe Note

`macmaxx sstream` is projected until it is run on the real 790 NVMe drive with an
uncached large file:

```sh
macmaxx sstream --model /path/to/cached-mlx-model --backend mlx --ram-gb 96 --measure-nvme --nvme-file /Volumes/790/large-file.bin --json
```

The `--nvme-file` input should be an existing large file on the real drive.
Do not quote the default `--nvme-bw` estimate as a measured 790 result.
