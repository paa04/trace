#!/usr/bin/env python3
# encoding: utf-8
"""Leave-one-out ablation study for TRACE features.

Trains the full TRACE model and four variants with one feature disabled each,
on multiple seeds. Produces an aggregate summary.json with mean +/- std and
the marginal contribution of each feature (delta relative to full).
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


# Per-configuration model-specific flags (everything common is in COMMON_OPTS).
CONFIGS = {
    "full": [
        "--time-encoder", "learnable",
        "--time-embedding-dim", "8",
        "--location-encoder", "relative",
        "--pooling", "attn",
        "--cascade-feature-dim", "7",
        "--use-degree-features",
        "--node-seq-encoder", "mha",
    ],
    "no_learnable_encoders": [
        "--time-encoder", "fixed",
        "--time-embedding-dim", "8",
        "--location-encoder", "fixed",
        "--pooling", "attn",
        "--cascade-feature-dim", "7",
        "--use-degree-features",
        "--node-seq-encoder", "mha",
    ],
    "no_attention_pooling": [
        "--time-encoder", "learnable",
        "--time-embedding-dim", "8",
        "--location-encoder", "relative",
        "--pooling", "mean",
        "--cascade-feature-dim", "7",
        "--use-degree-features",
        "--node-seq-encoder", "mha",
    ],
    "no_cascade_features": [
        "--time-encoder", "learnable",
        "--time-embedding-dim", "8",
        "--location-encoder", "relative",
        "--pooling", "attn",
        "--cascade-feature-dim", "0",
        "--use-degree-features",
        "--node-seq-encoder", "mha",
    ],
    "no_out_degree": [
        "--time-encoder", "learnable",
        "--time-embedding-dim", "8",
        "--location-encoder", "relative",
        "--pooling", "attn",
        "--cascade-feature-dim", "7",
        "--no-degree-features",
        "--node-seq-encoder", "mha",
    ],
}

# Common training hyperparameters (matching train_best.sh / compare_baseline_vs_trace.py).
COMMON_OPTS = [
    "--epochs", "100",
    "--batch-size", "64",
    "--learning-rate", "0.003",
    "--weight-decay", "0.0005",
    "--lr-scheduler", "cosine",
    "--lr-min", "1e-6",
    "--check-point", "5",
    "--early-stopping-patience", "10",
    "--early-stopping-min-delta", "0.001",
    "--gcn-out-channel", "32",
    "--require-cuda",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Leave-one-out feature ablation for TRACE.")
    parser.add_argument("--graph-file-path", required=True, help="Path to dataset JSON.")
    parser.add_argument("--seeds", default="42,43,44",
                        help="Comma-separated seeds or ranges (e.g. 42-44).")
    parser.add_argument("--configs", default=",".join(CONFIGS.keys()),
                        help="Comma-separated subset of configurations to run.")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--log-dir", default="log/ablation")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing per-seed logs instead of retraining.",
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

    restored = re.findall(
        r"restored best model.*?test_msle\s*=\s*([0-9.eE+-]+)", text
    )
    if restored:
        return {"best_test_msle": float(restored[-1])}

    test_vals = [float(x) for x in re.findall(r"test MSLE loss =\s+([0-9.eE+-]+)", text)]
    if not test_vals:
        raise RuntimeError(f"Cannot parse test MSLE from {log_path}")
    return {"best_test_msle": min(test_vals)}


def build_cmd(args, seed, config_name, log_path):
    cmd = [
        args.python_bin, "main.py",
        "--graph-file-path", args.graph_file_path,
        "--seed", str(seed),
        "--result-log", str(log_path),
    ]
    cmd += COMMON_OPTS
    cmd += CONFIGS[config_name]
    return cmd


def run_one(args, seed, config_name, log_path):
    cmd = build_cmd(args, seed, config_name, log_path)
    print(f"\n{'='*60}")
    print(f"Running config={config_name} | seed={seed}")
    print(f"{'='*60}")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return parse_metrics(log_path)


def mean_std(values):
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        raise SystemExit(f"Unknown configs: {unknown}. Known: {list(CONFIGS)}")
    if "full" not in configs:
        raise SystemExit("'full' must be in --configs for delta_to_full to make sense.")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = {}
        for config_name in configs:
            log_path = log_dir / f"seed{seed}_{config_name}.log"
            if args.skip_existing and log_path.exists() and log_path.stat().st_size > 0:
                print(f"Skipping config={config_name} seed={seed} — reusing existing log.")
                per_seed[str(seed)][config_name] = parse_metrics(log_path)["best_test_msle"]
                continue
            if log_path.exists():
                log_path.unlink()
            metrics = run_one(args, seed, config_name, log_path)
            per_seed[str(seed)][config_name] = metrics["best_test_msle"]

    # Aggregate per config.
    aggregate = {}
    for config_name in configs:
        values = [per_seed[str(s)][config_name] for s in seeds]
        mean, std = mean_std(values)
        aggregate[config_name] = {"mean": round(mean, 6), "std": round(std, 6)}

    # Delta to full: how much each ablation degrades MSLE.
    full_mean = aggregate["full"]["mean"]
    delta_to_full = {}
    for config_name in configs:
        if config_name == "full":
            continue
        abs_delta = aggregate[config_name]["mean"] - full_mean
        rel_pct = abs_delta / full_mean * 100 if full_mean != 0 else 0.0
        delta_to_full[config_name] = {
            "abs": round(abs_delta, 6),
            "rel_pct": round(rel_pct, 3),
        }

    summary = {
        "seeds": seeds,
        "configs": configs,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "delta_to_full": delta_to_full,
    }

    out_path = log_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Human-readable summary.
    print("\n" + "=" * 60)
    print("=== Ablation Summary (best test MSLE) ===")
    print("=" * 60)
    print(f"  {'config':<26} {'mean':>8} {'std':>8} {'Δ to full':>12}")
    for config_name in configs:
        agg = aggregate[config_name]
        if config_name == "full":
            delta_str = "(baseline)"
        else:
            d = delta_to_full[config_name]
            delta_str = f"+{d['abs']:.4f} ({d['rel_pct']:+.1f}%)"
        print(f"  {config_name:<26} {agg['mean']:>8.4f} {agg['std']:>8.4f} {delta_str:>12}")

    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
