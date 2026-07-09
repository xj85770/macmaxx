from __future__ import annotations

from pathlib import Path

SKILL_MD = """---
name: macmaxx
description: >-
  Use when a coding agent needs to run, interpret, extend, or verify macmaxx,
  the M5-native local-inference benchmark and leaderboard CLI for
  localmaxxing workflows.
---

# macmaxx

Use `macmaxx` for M5-native local LLM inference benchmarking, ceiling checks,
and leaderboard work. Treat it as localmaxxing infrastructure: it measures or
projects local model behavior on this Mac, writes run JSON under the configured
runs directory, and keeps honesty tags visible.

## Commands

- `macmaxx hardware`: detect this Mac and print tagged hardware facts.
- `macmaxx bench --model M --backend mlx`: run a local decode benchmark and
  write a tagged bench JSON.
- `macmaxx ceiling --model M --backend mlx`: compute a memory-bound decode
  ceiling from model size and bandwidth assumptions or measurements.
- `macmaxx kv-sweep --model M --backend mlx --levels 1024,4096`: measure
  context-length degradation.
- `macmaxx board`: scan run JSON and build the markdown leaderboard.
- `macmaxx sstream --model M --backend mlx`: estimate SSD-streaming inference limits.
- `macmaxx econ --model M --backend mlx`: compare projected local energy cost
  per 1M output tokens against editable cloud reference rates.

## Honesty Model

Keep trust tags intact. `banked` means measured by macmaxx or the local
filesystem scan. `projected` means derived from assumptions, such as power
watts, bandwidth fallbacks, RAM budgets, or physics ceilings.
`foreign-unverified` means imported JSON with recognizable throughput but no
macmaxx provenance. Cloud rates in `econ` are `reference`, not banked, and must
be verified before relying on them.

Do not invent benchmark data. If a command says to run `macmaxx bench` first,
run it or stop and report that the required banked data is missing.

## Examples

```bash
macmaxx hardware --json
macmaxx bench --model /path/to/cached-mlx-model --backend mlx -n 3 --json
macmaxx ceiling --model /path/to/cached-mlx-model --backend mlx --bw 287
macmaxx econ --model /path/to/cached-mlx-model --backend mlx --power-w 45 --kwh-cost 0.20
```
"""


class SkillInstallError(RuntimeError):
    pass


def skill_markdown() -> str:
    return SKILL_MD


def install_skill(directory: str | Path | None = None) -> Path:
    base_dir = Path.home() / ".claude" / "skills" if directory is None else Path(directory)
    target_dir = base_dir.expanduser() / "macmaxx"
    target_path = target_dir / "SKILL.md"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path.write_text(SKILL_MD)
    except OSError as exc:
        raise SkillInstallError(f"could not write macmaxx skill to {target_path}: {exc}") from exc
    return target_path
