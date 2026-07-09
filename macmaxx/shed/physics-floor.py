#!/usr/bin/env python3
"""kingship/physics-floor — compute the decode CEILING from MEASURED inputs, not vibes.

Rule 0d made concrete: the real limiter of local LLM decode is bytes-moved-per-token
divided by the bandwidth of whichever memory the weights actually live in.

NAMING (do not get this wrong — it flips sign per metric): bw/bytes upper-bounds
THROUGHPUT (max tokens/sec — a CEILING) and equivalently lower-bounds TIME per token
(a floor on latency). For a t/s question it is a CEILING: no measured t/s may exceed it;
if one does, an INPUT is wrong (see --bw caveat below), not physics.

--bw MUST be the READ-side bandwidth of the memory the weights stream from, matching the
compute path (--cpu-moe -> CPU read bw; full-GPU -> GPU read bw; model spills to SSD ->
the SSD random-read rate for the paged fraction). membw_mt prints "copy" and "R+W" — decode
weight-streaming is read-DOMINATED, which is NEITHER; measure a read-only kernel, or pass the
higher (R+W) figure only as a loose upper bound and expect the ceiling to over-report.

Every input is a MEASURED number you pass in — this script computes, it does not guess.

Example (GLM-5.2-UD-IQ2_M, M5 Max; NOTE regime: bw is 1-box, baseline t/s is 2-box daily driver —
do not mix regimes when you bank a result):
  physics-floor.py --active-gb 12.4 --hot-gb 9.1 --routed-gb 7.2 \
                   --bw 300 --base-tps 16 --base-tps-ctx 7.4 --draft-gb 0
"""
import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--active-gb', type=float, required=True,
                   help='GB of weights read per token (hot+routed). From gguf-meta arch + eff bits.')
    p.add_argument('--hot-gb', type=float, required=True,
                   help='GB loaded ONCE per forward pass, reused across all verified tokens '
                        '(attention + shared expert + dense + output head).')
    p.add_argument('--routed-gb', type=float, required=True,
                   help='GB of routed MoE experts — grows toward K-fold under the union tax.')
    p.add_argument('--bw', type=float, required=True,
                   help='MEASURED READ-side weight bandwidth GB/s, matching the compute path '
                        '(--cpu-moe -> CPU read bw; full-GPU -> GPU read bw). NOT the memcpy R+W figure.')
    p.add_argument('--draft-gb', type=float, default=0.0,
                   help='GB the draft adds per verify step (native MTP ~0; a 17GB external draft is NOT 0). '
                        'Added to the spec-dec verify cost so the ranking is honest.')
    p.add_argument('--base-tps', type=float, default=None, help='MEASURED baseline t/s (short ctx) for the sanity check.')
    p.add_argument('--base-tps-ctx', type=float, default=None, help='MEASURED baseline t/s at working context.')
    a = p.parse_args()

    ceiling = a.bw / a.active_gb
    print(f"Physics CEILING (memory-bound decode throughput): {a.bw:.0f} GB/s / {a.active_gb:.1f} GB/tok "
          f"= {ceiling:.1f} t/s max")
    if a.base_tps:
        ratio = a.base_tps / ceiling
        # window is a HEURISTIC tripwire, not a measured constant: >1.0 is physically impossible
        # (input wrong); very low means a DIFFERENT limiter binds (SSD paging, RPC, compute) — not
        # necessarily bw/active-gb. Treat a trip as "go find which input/limiter is wrong", not a fix.
        if ratio > 1.02:
            verdict = "IMPOSSIBLE — an input is wrong (likely --bw read-vs-copy, or active-gb)"
        elif ratio < 0.3:
            verdict = "LOW — a different limiter may bind (SSD random-read, RPC, compute); check before trusting"
        else:
            verdict = "coherent"
        print(f"  measured baseline {a.base_tps} t/s = {ratio*100:.0f}% of ceiling -> {verdict}")

    print("\nSpeculative-decoding ceiling (lossless IF verify is exact — that itself needs measuring):")
    print(f"{'L(accept)':>9} {'overlap':>8} {'speedup':>8}", end='')
    if a.base_tps: print(f" {'t/s@short':>10}", end='')
    if a.base_tps_ctx: print(f" {'t/s@ctx':>8}", end='')
    print()
    for L in (1.6, 1.8, 2.2, 2.5, 3.1):
        for ov in (0.3, 0.6):           # fraction of experts adjacent tokens share (measure real value)
            K = L + 1                                   # modeling choice: K drafted, L accepted/cycle
            union = 1 + (K - 1) * (1 - ov)              # 1.0 = full overlap (no tax); 0 = all distinct
            verify_read = a.hot_gb + a.routed_gb * union + a.draft_gb   # draft cost included (fix: not free)
            speedup = (L * (a.hot_gb + a.routed_gb)) / verify_read
            line = f"{L:>9} {ov:>8} {speedup:>7.2f}x"
            if a.base_tps:     line += f" {a.base_tps*speedup:>9.1f}"
            if a.base_tps_ctx: line += f" {a.base_tps_ctx*speedup:>7.1f}"
            print(line)
    print("\nNote: L (accepted length) and overlap are MEASURABLE — run the real A/B and replace these"
          "\nsweeps with the observed numbers before banking any speedup as fact.")

if __name__ == '__main__':
    main()
