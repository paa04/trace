#!/usr/bin/env python3
# encoding: utf-8
"""
Convert CasFlow Weibo dataset.txt to TRACE temporal JSON format.

Input format (per line):
    <msg_id>\t<root_user>\t<publish_unix>\t<retweet_count>\t<path:delta_sec> ...

Output: JSON list of cascade dicts compatible with TRACE, including node_timestamps.
"""

import argparse
import json


def parse_args():
    p = argparse.ArgumentParser(description="Convert CasFlow Weibo to TRACE JSON.")
    p.add_argument("--input", default="./data/weibo/dataset.txt", help="Path to dataset.txt")
    p.add_argument("--output", default="./data/weibo/weibo_temporal.json", help="Output JSON path")
    p.add_argument("--observation-seconds", type=int, default=7200, help="Observation window in seconds (default 2h=7200)")
    p.add_argument("--prediction-seconds", type=int, default=86400, help="Total window for activated_size (default 24h=86400)")
    p.add_argument("--min-cascade-size", type=int, default=10, help="Minimum retweets to keep cascade")
    p.add_argument("--max-observed-nodes", type=int, default=0, help="Cap observed nodes (0=no cap)")
    return p.parse_args()


def parse_cascade(line):
    parts = line.strip().split("\t")
    if len(parts) < 5:
        return None
    msg_id = parts[0]
    root_user = parts[1]
    publish_time = int(parts[2])
    retweet_count = int(parts[3])
    retweets_raw = parts[4].split()

    retweets = []
    for token in retweets_raw:
        path_str, delta_str = token.rsplit(":", 1)
        users_in_path = path_str.split("/")
        delta_sec = int(delta_str)
        retweet_user = users_in_path[-1]
        parent_user = users_in_path[-2] if len(users_in_path) >= 2 else None
        retweets.append({
            "user": retweet_user,
            "parent": parent_user,
            "delta_sec": delta_sec,
            "path": users_in_path,
        })

    return {
        "msg_id": msg_id,
        "root_user": root_user,
        "publish_time": publish_time,
        "retweet_count": retweet_count,
        "retweets": retweets,
    }


def build_cascade(parsed, args):
    obs_sec = args.observation_seconds
    pred_sec = args.prediction_seconds

    retweets = parsed["retweets"]

    # All retweets within prediction window → activated_size
    all_within_pred = [r for r in retweets if r["delta_sec"] <= pred_sec]
    activated_size = len(all_within_pred)

    if activated_size < args.min_cascade_size:
        return None

    # Observed = within observation window
    observed = [r for r in retweets if r["delta_sec"] <= obs_sec]
    observed.sort(key=lambda r: r["delta_sec"])

    if len(observed) < 2:
        return None

    if args.max_observed_nodes > 0 and len(observed) > args.max_observed_nodes:
        observed = observed[:args.max_observed_nodes]

    # Build node set (ordered by first appearance)
    seen = {}
    ordered_nodes = []
    for r in observed:
        uid = r["user"]
        if uid not in seen:
            seen[uid] = r["delta_sec"]
            ordered_nodes.append(uid)

    if len(ordered_nodes) < 2:
        return None

    node_set = set(ordered_nodes)

    # Build edges (parent → child) within observed nodes
    edges = []
    edge_set = set()
    for r in observed:
        if r["parent"] and r["parent"] in node_set and r["user"] in node_set:
            e = (r["parent"], r["user"])
            if e not in edge_set and e[0] != e[1]:
                edges.append(list(e))
                edge_set.add(e)

    if len(edges) < 1:
        return None

    # Node timestamps (seconds from cascade start)
    node_timestamps = {}
    for uid in ordered_nodes:
        node_timestamps[uid] = seen[uid]

    return {
        "nodes": ordered_nodes,
        "edges": edges,
        "node_timestamps": node_timestamps,
        "activated_size": activated_size,
        "observed_nodes": len(ordered_nodes),
        "window_seconds": float(obs_sec),
    }


def main():
    args = parse_args()
    print(f"Reading {args.input} ...")

    cascades = []
    skipped = 0

    with open(args.input, encoding="utf-8") as f:
        for i, line in enumerate(f):
            parsed = parse_cascade(line)
            if parsed is None:
                skipped += 1
                continue
            cascade = build_cascade(parsed, args)
            if cascade is None:
                skipped += 1
                continue
            cascades.append(cascade)

            if (i + 1) % 20000 == 0:
                print(f"  processed {i + 1} lines, kept {len(cascades)} cascades")

    print(f"\nTotal lines: {i + 1}")
    print(f"Kept cascades: {len(cascades)}")
    print(f"Skipped: {skipped}")

    # Stats
    sizes = [c["activated_size"] for c in cascades]
    obs = [c["observed_nodes"] for c in cascades]
    import numpy as np
    sizes = np.array(sizes)
    obs = np.array(obs)
    print(f"\nactivated_size: min={sizes.min()} median={np.median(sizes):.0f} mean={sizes.mean():.1f} p90={np.percentile(sizes, 90):.0f} max={sizes.max()}")
    print(f"observed_nodes: min={obs.min()} median={np.median(obs):.0f} mean={obs.mean():.1f} p90={np.percentile(obs, 90):.0f} max={obs.max()}")

    # Check timestamps coverage
    has_ts = sum(1 for c in cascades if c.get("node_timestamps"))
    print(f"Cascades with timestamps: {has_ts}/{len(cascades)}")

    print(f"\nWriting {args.output} ...")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(cascades, f, ensure_ascii=False)
    print(f"Done. File size: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    import os
    main()
