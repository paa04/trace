#!/usr/bin/env python3
# encoding: utf-8

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="A/B benchmark on multiple seeds: no-community vs hierarchical community features."
    )

    parser.add_argument("--graph-file-path", required=True, help="Path to dataset JSON.")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds, e.g. 42,43,44")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--check-point", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--time-embedding-dim", type=int, default=8)
    parser.add_argument("--time-scale", type=float, default=3600.0)
    parser.add_argument("--time-omega", type=float, default=0.001)
    parser.add_argument("--community-feature-dim", type=int, default=3)
    parser.add_argument("--community-id-embedding-dim", type=int, default=4)
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable for training runs.")
    parser.add_argument("--log-dir", default="log/seed_ablation_cuda")
    return parser.parse_args()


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
        "--time-embedding-dim",
        str(args.time_embedding_dim),
        "--time-scale",
        str(args.time_scale),
        "--time-omega",
        str(args.time_omega),
        "--result-log",
        str(log_path),
        "--require-cuda",
    ]

    if mode == "no_comm":
        cmd += ["--community-feature-dim", "0", "--community-id-embedding-dim", "0"]
    elif mode == "comm":
        cmd += [
            "--community-feature-dim",
            str(args.community_feature_dim),
            "--community-id-embedding-dim",
            str(args.community_id_embedding_dim),
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print("Running:", " ".join(cmd))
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
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    results = {"no_comm": {}, "comm": {}}
    for seed in seeds:
        for mode in ("no_comm", "comm"):
            log_path = log_dir / f"seed{seed}_{mode}.log"
            if log_path.exists():
                log_path.unlink()
            metrics = run_one(args, seed, mode, log_path)
            results[mode][str(seed)] = metrics

    no_comm_best = [results["no_comm"][str(s)]["best_test_msle"] for s in seeds]
    comm_best = [results["comm"][str(s)]["best_test_msle"] for s in seeds]
    deltas = [a - b for a, b in zip(no_comm_best, comm_best)]  # positive => comm better

    no_comm_mean, no_comm_std = mean_std(no_comm_best)
    comm_mean, comm_std = mean_std(comm_best)
    delta_mean, delta_std = mean_std(deltas)

    summary = {
        "seeds": seeds,
        "per_seed": {
            str(seed): {
                "no_comm_best_test_msle": results["no_comm"][str(seed)]["best_test_msle"],
                "comm_best_test_msle": results["comm"][str(seed)]["best_test_msle"],
                "delta_no_minus_comm": results["no_comm"][str(seed)]["best_test_msle"]
                - results["comm"][str(seed)]["best_test_msle"],
            }
            for seed in seeds
        },
        "aggregate": {
            "no_comm_best_test_msle_mean": no_comm_mean,
            "no_comm_best_test_msle_std": no_comm_std,
            "comm_best_test_msle_mean": comm_mean,
            "comm_best_test_msle_std": comm_std,
            "delta_no_minus_comm_mean": delta_mean,
            "delta_no_minus_comm_std": delta_std,
        },
    }

    print("\n=== A/B Summary (best test MSLE) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out_json = log_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary to {out_json}")


if __name__ == "__main__":
    main()
