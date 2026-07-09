from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from typing import cast

from macmaxx.backends.base import BackendRunError, BackendUnavailable
from macmaxx.bench import (
    DEFAULT_ACTIVE_POWER_W,
    DEFAULT_PROMPT,
    backend_for_name,
    print_bench_human,
    run_bench,
)
from macmaxx.board import build_leaderboard
from macmaxx.ceiling import CeilingError, print_ceiling_human, run_ceiling
from macmaxx.econ import EconError, EconNoBenchError, print_econ_human, run_econ
from macmaxx.hardware import detect_hardware
from macmaxx.kvsweep import parse_levels, print_kv_sweep_human, run_kv_sweep
from macmaxx.skill import SkillInstallError, install_skill, skill_markdown
from macmaxx.snap import (
    CardSpec,
    bench_card_spec,
    board_card_spec,
    ceiling_card_spec,
    econ_card_spec,
    kv_sweep_card_spec,
    render_card,
    sstream_card_spec,
)
from macmaxx.sstream import SStreamError, print_sstream_human, run_sstream


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    typed_handler = cast(Callable[[argparse.Namespace], int], handler)
    return typed_handler(args)


def build_parser() -> argparse.ArgumentParser:
    json_parent = argparse.ArgumentParser(add_help=False)
    json_parent.add_argument("--json", action="store_true", help="emit JSON")

    parser = argparse.ArgumentParser(prog="macmaxx")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    subparsers = parser.add_subparsers(dest="command")

    hardware = subparsers.add_parser("hardware", parents=[json_parent], help="detect this Mac")
    hardware.set_defaults(handler=_handle_hardware)

    bench = subparsers.add_parser("bench", parents=[json_parent], help="run a decode benchmark")
    bench.add_argument(
        "--model",
        required=True,
        help="local path or already-cached Hugging Face model id",
    )
    bench.add_argument(
        "--backend",
        default="mlx",
        choices=["mlx", "ollama"],
        help="backend adapter",
    )
    bench.add_argument("-n", "--iterations", type=int, default=3, help="timed iterations")
    bench.add_argument("--n-predict", type=int, default=64, help="tokens to generate per iteration")
    bench.add_argument("--prompt", default=DEFAULT_PROMPT, help="benchmark prompt")
    bench.add_argument(
        "--power-w",
        type=float,
        default=DEFAULT_ACTIVE_POWER_W,
        help="assumed active power in watts for projected energy/token",
    )
    bench.add_argument("--snap", action="store_true", help="render a shareable PNG result card")
    bench.set_defaults(handler=_handle_bench)

    board = subparsers.add_parser("board", parents=[json_parent], help="build leaderboard")
    board.add_argument("--snap", action="store_true", help="render a shareable PNG result card")
    board.set_defaults(handler=_handle_board)

    ceiling = subparsers.add_parser("ceiling", parents=[json_parent], help="compute decode ceiling")
    ceiling.add_argument(
        "--model",
        required=True,
        help="local path or already-cached Hugging Face model id",
    )
    ceiling.add_argument("--backend", default="mlx", choices=["mlx"], help="backend adapter")
    bw_group = ceiling.add_mutually_exclusive_group()
    bw_group.add_argument("--bw", type=float, help="read bandwidth in GB/s")
    bw_group.add_argument("--measure-bw", action="store_true", help="run membw_read first")
    ceiling.add_argument(
        "--bw-path",
        choices=["cpu", "gpu"],
        default="cpu",
        help="path represented by --bw; gpu only with an explicitly supplied GPU bandwidth",
    )
    ceiling.add_argument("--snap", action="store_true", help="render a shareable PNG result card")
    ceiling.set_defaults(handler=_handle_ceiling)

    sstream = subparsers.add_parser(
        "sstream",
        parents=[json_parent],
        help="compute SSD-stream inference ceiling",
    )
    sstream.add_argument(
        "--model",
        required=True,
        help="local path or already-cached Hugging Face model id",
    )
    sstream.add_argument("--backend", default="mlx", choices=["mlx"], help="backend adapter")
    sstream.add_argument(
        "--nvme-path",
        help=(
            "directory for --measure-nvme temp write/read, or existing file; "
            "write-then-read is cache-suspect on big-RAM Macs"
        ),
    )
    sstream.add_argument(
        "--nvme-file",
        help=(
            "existing >=1 GiB file to read when --measure-nvme is used; preferred "
            "over temp write/read"
        ),
    )
    nvme_group = sstream.add_mutually_exclusive_group()
    nvme_group.add_argument("--nvme-bw", type=float, help="NVMe sequential read bandwidth in GB/s")
    nvme_group.add_argument(
        "--measure-nvme",
        action="store_true",
        help="run a sequential read benchmark under --nvme-path",
    )
    sstream.add_argument(
        "--ram-gb",
        type=float,
        help="RAM budget in GB; defaults to 0.85 * detected unified RAM",
    )
    sstream.add_argument("--snap", action="store_true", help="render a shareable PNG result card")
    sstream.set_defaults(handler=_handle_sstream)

    kv_sweep = subparsers.add_parser(
        "kv-sweep",
        parents=[json_parent],
        help="run a context-length degradation sweep",
    )
    kv_sweep.add_argument(
        "--model",
        required=True,
        help="local path or already-cached Hugging Face model id",
    )
    kv_sweep.add_argument("--backend", default="mlx", choices=["mlx"], help="backend adapter")
    kv_sweep.add_argument(
        "--levels",
        required=True,
        type=parse_levels,
        help="comma-separated tokens",
    )
    kv_sweep.add_argument("-n", "--iterations", type=int, default=2, help="timed iterations")
    kv_sweep.add_argument("--snap", action="store_true", help="render a shareable PNG result card")
    kv_sweep.set_defaults(handler=_handle_kv_sweep)

    econ = subparsers.add_parser(
        "econ",
        parents=[json_parent],
        help="compare projected local token cost with cloud reference prices",
    )
    econ.add_argument(
        "--model",
        required=True,
        help="local path or already-cached Hugging Face model id",
    )
    econ.add_argument("--backend", default="mlx", choices=["mlx"], help="backend adapter")
    econ.add_argument(
        "--power-w",
        type=float,
        default=45.0,
        help="assumed active power in watts for projected local energy/token",
    )
    econ.add_argument(
        "--kwh-cost",
        type=float,
        default=0.20,
        help="assumed electricity price in USD/kWh",
    )
    econ.add_argument("--snap", action="store_true", help="render a shareable PNG result card")
    econ.set_defaults(handler=_handle_econ)

    skill = subparsers.add_parser("skill", help="print or install the macmaxx agent skill")
    skill_subparsers = skill.add_subparsers(dest="skill_command")
    skill_print = skill_subparsers.add_parser("print", help="print the macmaxx SKILL.md")
    skill_print.set_defaults(handler=_handle_skill_print)
    skill_install = skill_subparsers.add_parser("install", help="install the macmaxx SKILL.md")
    skill_install.add_argument(
        "--dir",
        default=None,
        help="skills directory; defaults to ~/.claude/skills",
    )
    skill_install.set_defaults(handler=_handle_skill_install)
    skill.set_defaults(handler=_handle_skill_missing)

    return parser


def _handle_hardware(args: argparse.Namespace) -> int:
    try:
        hardware = detect_hardware()
    except Exception as exc:
        print(f"hardware failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(hardware.to_dict(), indent=2, sort_keys=True))
        return 0

    for field, payload in hardware.to_dict().items():
        if isinstance(payload, dict):
            value = payload["value"]
            source = payload["source"]
            trust = payload["trust"]
            unit = payload.get("unit") or ""
            print(f"{field}: {value} {unit} [{trust}/{source}]".strip())
    return 0


def _handle_bench(args: argparse.Namespace) -> int:
    try:
        result = run_bench(
            backend=backend_for_name(args.backend, model=args.model),
            model=args.model,
            iterations=args.iterations,
            n_predict=args.n_predict,
            prompt=args.prompt,
            active_power_w=args.power_w,
        )
    except BackendUnavailable as exc:
        print(f"bench backend unavailable: {exc}", file=sys.stderr)
        return 2
    except BackendRunError as exc:
        print(f"bench backend run failed: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"bench invalid input: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"bench failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.payload, indent=2, sort_keys=True))
    else:
        print(print_bench_human(result))
    if args.snap:
        _print_snap(bench_card_spec(result))
    return 0


def _handle_board(args: argparse.Namespace) -> int:
    try:
        result = build_leaderboard()
    except Exception as exc:
        print(f"board failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "output_path": str(result.output_path),
                    "rows": len(result.rows),
                    "skipped_foreign": {
                        "value": result.skipped_foreign,
                        "trust": "banked",
                        "source": "filesystem scan",
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(result.markdown)
    if args.snap:
        _print_snap(board_card_spec(result))
    return 0


def _handle_ceiling(args: argparse.Namespace) -> int:
    try:
        result = run_ceiling(
            model=args.model,
            backend=args.backend,
            bw_gbps=args.bw,
            measure_bw=args.measure_bw,
            bw_path=args.bw_path,
        )
    except CeilingError as exc:
        return _handle_ceiling_error("ceiling", exc)
    except Exception as exc:
        print(f"ceiling failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(print_ceiling_human(result))
    if args.snap:
        _print_snap(ceiling_card_spec(result))
    return 0


def _handle_sstream(args: argparse.Namespace) -> int:
    try:
        result = run_sstream(
            model=args.model,
            backend=args.backend,
            nvme_path=args.nvme_path,
            nvme_file=args.nvme_file,
            nvme_bw_gbps=args.nvme_bw,
            measure_nvme=args.measure_nvme,
            ram_gb=args.ram_gb,
        )
    except SStreamError as exc:
        print(f"sstream failed: {exc}", file=sys.stderr)
        return 1
    except CeilingError as exc:
        return _handle_ceiling_error("sstream", exc)
    except Exception as exc:
        print(f"sstream failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(print_sstream_human(result))
    if args.snap:
        _print_snap(sstream_card_spec(result))
    return 0


def _handle_kv_sweep(args: argparse.Namespace) -> int:
    try:
        result = run_kv_sweep(
            backend=backend_for_name(args.backend, model=args.model),
            model=args.model,
            levels=args.levels,
            iterations=args.iterations,
        )
    except BackendUnavailable as exc:
        print(f"kv-sweep backend unavailable: {exc}", file=sys.stderr)
        return 2
    except BackendRunError as exc:
        print(f"kv-sweep backend run failed: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"kv-sweep invalid input: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"kv-sweep failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.payload, indent=2, sort_keys=True))
    else:
        print(print_kv_sweep_human(result))
    if args.snap:
        _print_snap(kv_sweep_card_spec(result))
    return 0


def _handle_econ(args: argparse.Namespace) -> int:
    try:
        result = run_econ(
            model=args.model,
            backend=args.backend,
            power_w=args.power_w,
            kwh_cost=args.kwh_cost,
        )
    except EconNoBenchError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except EconError as exc:
        print(f"econ failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"econ failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(print_econ_human(result))
    if args.snap:
        _print_snap(econ_card_spec(result))
    return 0


def _handle_skill_print(args: argparse.Namespace) -> int:
    del args
    print(skill_markdown())
    return 0


def _handle_skill_install(args: argparse.Namespace) -> int:
    try:
        path = install_skill(args.dir)
    except SkillInstallError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(path)
    return 0


def _handle_skill_missing(args: argparse.Namespace) -> int:
    del args
    print("skill: choose one of: print, install", file=sys.stderr)
    return 2


def _handle_ceiling_error(command: str, exc: CeilingError) -> int:
    message = str(exc)
    if message.startswith("model not found on disk"):
        print(f"{command} model not found: {message}", file=sys.stderr)
        return 2
    if message.startswith("required shed script missing"):
        print(f"{command} missing shed script: {message}", file=sys.stderr)
        return 2
    if message.startswith("physics-floor.py failed"):
        print(f"{command} physics-floor non-zero exit: {message}", file=sys.stderr)
        return 1
    print(f"{command} failed: {message}", file=sys.stderr)
    return 1


def _print_snap(spec: CardSpec) -> None:
    try:
        path = render_card(spec)
    except Exception as exc:
        print(f"snap failed: {exc}", file=sys.stderr)
        return
    print(f"snap: {path}")
