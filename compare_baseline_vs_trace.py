#!/usr/bin/env python3
# encoding: utf-8
"""
A/B benchmark: baseline model vs TRACE model.

Baseline uses: no time encoding, fixed sinusoidal position encoding,
mean pooling, no cascade features, no degree features.

TRACE uses: learnable time & position encoders, attention pooling,
cascade features, degree features, MHA node-seq encoder.

Both share the same optimized hyperparameters (lr, batch size, etc.).
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="A/B benchmark: baseline model vs TRACE."
    )
    parser.add_argument("--graph-file-path", required=True, help="Path to dataset JSON.")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds or ranges (e.g. 42-44).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--log-dir", default="log/baseline_vs_trace")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing per-seed logs instead of retraining (parses metrics directly).",
    )
    return parser.parse_args()


def parse_seeds(seed_spec):
    seeds = []
    for part in seed_spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            seeds.extend(range(int(left.strip()), int(right.strip()) + 1))
        else:
            seeds.append(int(token))
    seen = set()
    return [s for s in seeds if not (s in seen or seen.add(s))]


def parse_metrics(log_path):
    text = Path(log_path).read_text(encoding="utf-8", errors="ignore")

    # Try to get restored best model metrics first (early stopping)
    restored = re.findall(
        r"restored best model.*?test_msle\s*=\s*([0-9.eE+-]+)", text
    )
    if restored:
        best_test = float(restored[-1])
    else:
        test_vals = [float(x) for x in re.findall(r"test MSLE loss =\s+([0-9.eE+-]+)", text)]
        if not test_vals:
            raise RuntimeError(f"Cannot parse test MSLE from {log_path}")
        best_test = min(test_vals)

    return {"best_test_msle": best_test}


def build_cmd(args, seed, mode, log_path):
    """Build main.py command for baseline or trace mode."""
    # Common hyperparameters
    cmd = [
        args.python_bin, "main.py",
        "--graph-file-path", args.graph_file_path,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--weight-decay", str(args.weight_decay),
        "--lr-scheduler", "cosine",
        "--lr-min", "1e-6",
        "--check-point", "5",
        "--early-stopping-patience", "10",
        "--early-stopping-min-delta", "0.001",
        "--gcn-out-channel", "32",
        "--seed", str(seed),
        "--result-log", str(log_path),
        "--require-cuda",
    ]

    if mode == "baseline":
        # Baseline model: no temporal, no cascade features, no degree,
        # fixed sinusoidal positional encoding, mean pooling, no seq encoder.
        cmd += [
            "--time-embedding-dim", "0",
            "--location-encoder", "fixed",
            "--pooling", "mean",
            "--cascade-feature-dim", "0",
            "--node-seq-encoder", "none",
            "--no-degree-features",
        ]
    elif mode == "trace":
        cmd += [
            "--time-encoder", "learnable",
            "--time-embedding-dim", "8",
            "--location-encoder", "relative",
            "--pooling", "attn",
            "--cascade-feature-dim", "7",
            "--use-degree-features",
            "--node-seq-encoder", "mha",
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return cmd


def run_one(args, seed, mode, log_path):
    cmd = build_cmd(args, seed, mode, log_path)
    print(f"\n{'='*60}")
    print(f"Running {mode} | seed={seed}")
    print(f"{'='*60}")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return parse_metrics(log_path)


def mean_std(values):
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    results = {"baseline": {}, "trace": {}}

    for seed in seeds:
        for mode in ("baseline", "trace"):
            log_path = log_dir / f"seed{seed}_{mode}.log"
            if args.skip_existing and log_path.exists() and log_path.stat().st_size > 0:
                print(f"Skipping {mode} seed={seed} — reusing existing log: {log_path}")
                results[mode][str(seed)] = parse_metrics(log_path)
                continue
            if log_path.exists():
                log_path.unlink()
            results[mode][str(seed)] = run_one(args, seed, mode, log_path)

    baseline_vals = [results["baseline"][str(s)]["best_test_msle"] for s in seeds]
    trace_vals = [results["trace"][str(s)]["best_test_msle"] for s in seeds]
    deltas = [b - t for b, t in zip(baseline_vals, trace_vals)]

    b_mean, b_std = mean_std(baseline_vals)
    t_mean, t_std = mean_std(trace_vals)
    d_mean, d_std = mean_std(deltas)
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)

    summary = {
        "seeds": seeds,
        "per_seed": {
            str(seed): {
                "baseline_test_msle": results["baseline"][str(seed)]["best_test_msle"],
                "trace_test_msle": results["trace"][str(seed)]["best_test_msle"],
                "delta_baseline_minus_trace": results["baseline"][str(seed)]["best_test_msle"]
                - results["trace"][str(seed)]["best_test_msle"],
            }
            for seed in seeds
        },
        "aggregate": {
            "baseline_mean": round(b_mean, 6),
            "baseline_std": round(b_std, 6),
            "trace_mean": round(t_mean, 6),
            "trace_std": round(t_std, 6),
            "delta_mean": round(d_mean, 6),
            "delta_std": round(d_std, 6),
            "trace_wins": wins,
            "trace_losses": losses,
            "trace_win_rate": round(wins / len(deltas), 2),
            "improvement_pct": round((b_mean - t_mean) / b_mean * 100, 2),
        },
    }

    print("\n" + "=" * 60)
    print("=== Baseline vs TRACE Summary (best test MSLE) ===")
    print("=" * 60)
    for seed in seeds:
        s = summary["per_seed"][str(seed)]
        winner = "TRACE" if s["delta_baseline_minus_trace"] > 0 else "Baseline"
        print(f"  Seed {seed}: baseline={s['baseline_test_msle']:.4f}  trace={s['trace_test_msle']:.4f}  Δ={s['delta_baseline_minus_trace']:+.4f}  [{winner}]")
    print(f"\n  Baseline: {b_mean:.4f} ± {b_std:.4f}")
    print(f"  TRACE:    {t_mean:.4f} ± {t_std:.4f}")
    print(f"  TRACE wins: {wins}/{len(seeds)} ({summary['aggregate']['improvement_pct']}% improvement)")

    out_path = log_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
