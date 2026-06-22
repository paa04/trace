#!/usr/bin/env python3
# encoding: utf-8

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="A/B benchmark: original (no time embedding) vs temporal model with CUDA requirement."
    )

    parser.add_argument("--graph-file-path", required=True, help="Path to dataset JSON.")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--check-point", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--time-embedding-dim", type=int, default=8, help="Temporal variant value.")
    parser.add_argument("--time-scale", type=float, default=3600.0)
    parser.add_argument("--time-omega", type=float, default=0.001)
    parser.add_argument("--community-feature-dim", type=int, default=0)
    parser.add_argument("--community-id-embedding-dim", type=int, default=0)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--log-dir", default="log/temporal_vs_original_cuda")

    return parser.parse_args()


def parse_seeds(seed_spec):
    seeds = []

    for part in seed_spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            if end < start:
                raise ValueError(f"Invalid seed range: {token}")
            seeds.extend(list(range(start, end + 1)))
        else:
            seeds.append(int(token))

    # Keep order while removing duplicates.
    seen = set()
    ordered = []
    for seed in seeds:
        if seed not in seen:
            seen.add(seed)
            ordered.append(seed)

    if not ordered:
        raise ValueError("No valid seeds parsed from --seeds")
    return ordered


def parse_metrics(log_path):
    text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    test_vals = [float(x) for x in re.findall(r"test MSLE loss =\s+([0-9.eE+-]+)", text)]
    valid_vals = [float(x) for x in re.findall(r"valid MSLE loss in this epoch =\s+([0-9.eE+-]+)", text)]
    corr_vals = [float(x) for x in re.findall(r"statistic=np.float32\(([0-9eE+\-.]+)\)", text)]

    if not test_vals:
        raise RuntimeError(f"Cannot parse test MSLE from {log_path}")
    return {
        "best_test_msle": min(test_vals),
        "last_test_msle": test_vals[-1],
        "best_valid_msle": min(valid_vals) if valid_vals else None,
        "last_corr": corr_vals[-1] if corr_vals else None,
    }


def run_one(args, seed, mode, log_path):
    cmd = [
        args.python_bin,
        "main.py",
        "--graph-file-path",
        args.graph_file_path,
        "--epochs",
        str(args.epochs),
        "--check-point",
        str(args.check_point),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--seed",
        str(seed),
        "--time-scale",
        str(args.time_scale),
        "--time-omega",
        str(args.time_omega),
        "--community-feature-dim",
        str(args.community_feature_dim),
        "--community-id-embedding-dim",
        str(args.community_id_embedding_dim),
        "--result-log",
        str(log_path),
        "--require-cuda",
    ]

    if mode == "original":
        cmd += ["--time-embedding-dim", "0"]
    elif mode == "temporal":
        cmd += ["--time-embedding-dim", str(args.time_embedding_dim)]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print("Running:", " ".join(cmd))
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

    results = {"original": {}, "temporal": {}}
    for seed in seeds:
        for mode in ("original", "temporal"):
            log_path = log_dir / f"seed{seed}_{mode}.log"
            if log_path.exists():
                log_path.unlink()
            results[mode][str(seed)] = run_one(args, seed, mode, log_path)

    original_best = [results["original"][str(s)]["best_test_msle"] for s in seeds]
    temporal_best = [results["temporal"][str(s)]["best_test_msle"] for s in seeds]
    deltas = [o - t for o, t in zip(original_best, temporal_best)]  # positive => temporal better

    original_mean, original_std = mean_std(original_best)
    temporal_mean, temporal_std = mean_std(temporal_best)
    delta_mean, delta_std = mean_std(deltas)
    wins = sum(1 for x in deltas if x > 0)
    ties = sum(1 for x in deltas if x == 0)
    losses = sum(1 for x in deltas if x < 0)
    win_rate = wins / len(deltas)

    summary = {
        "seeds": seeds,
        "per_seed": {
            str(seed): {
                "original_best_test_msle": results["original"][str(seed)]["best_test_msle"],
                "temporal_best_test_msle": results["temporal"][str(seed)]["best_test_msle"],
                "delta_original_minus_temporal": results["original"][str(seed)]["best_test_msle"]
                - results["temporal"][str(seed)]["best_test_msle"],
            }
            for seed in seeds
        },
        "aggregate": {
            "original_best_test_msle_mean": original_mean,
            "original_best_test_msle_std": original_std,
            "temporal_best_test_msle_mean": temporal_mean,
            "temporal_best_test_msle_std": temporal_std,
            "delta_original_minus_temporal_mean": delta_mean,
            "delta_original_minus_temporal_std": delta_std,
            "temporal_wins": wins,
            "temporal_losses": losses,
            "temporal_ties": ties,
            "temporal_win_rate": win_rate,
        },
    }

    print("\n=== Temporal vs Original Summary (best test MSLE) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out_path = log_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
