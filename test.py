#!/usr/bin/env python3
# encoding: utf-8

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from TRACE import TRACETrainer
from param_parser import parameter_parser


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "weibo_relative_pos.pt"
DATASET = ROOT / "data" / "weibo" / "weibo_temporal_2h_v2.json"

CASCADES_PER_CLASS = 10
EPSILON = 1.0  

CLASSES = [
    ("Малые",   lambda y: y < 20),
    ("Средние", lambda y: 20 <= y < 100),
    ("Большие", lambda y: y >= 100),
]


def expert_score(L: float) -> int:
    if L < 0.1:
        return 5
    if L < 0.5:
        return 4
    if L < 1.0:
        return 3
    if L < 2.0:
        return 2
    return 1


def quality_label(L: float) -> str:
    if L < 0.1:
        return "отличное"
    if L < 0.5:
        return "хорошее"
    if L < 1.0:
        return "приемлемое"
    if L < 2.0:
        return "плохое"
    return "неуд."


def build_args() -> SimpleNamespace:
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]]
        defaults = vars(parameter_parser())
    finally:
        sys.argv = old_argv

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}


    safe_defaults = {"cascade_feature_dim": 0, "use_degree_features": False}
    merged = dict(defaults)
    for key, val in safe_defaults.items():
        if key not in checkpoint_args:
            merged[key] = val
    merged.update(checkpoint_args)
    merged["graph_file_path"] = str(DATASET)
    merged["load_checkpoint_path"] = str(CHECKPOINT)
    merged["mode"] = "predict"
    merged["predict_examples"] = 0
    merged["force_cpu"] = True
    merged["require_cuda"] = False
    merged["save_checkpoint_path"] = ""
    merged["predict_output_path"] = ""
    return SimpleNamespace(**merged)


def prepare_sample(sample: dict) -> dict:
    prepared = dict(sample)
    prepared.setdefault("activated_size", 0)
    prepared.setdefault("observed_nodes", len(prepared.get("nodes", [])))
    prepared.setdefault("window_seconds", 3600.0)
    if "node_timestamps" not in prepared:
        prepared["node_timestamps"] = {
            str(node_id): float(idx) for idx, node_id in enumerate(prepared.get("nodes", []))
        }
    return prepared


def collect_samples(dataset: list) -> dict:
    n = len(dataset)
    test_start = int(n * 0.8)
    test_set = dataset[test_start:]
    print(f"Размер тестового среза: {len(test_set)} каскадов")

    bucket = {name: [] for name, _ in CLASSES}
    for sample in test_set:
        y = sample.get("activated_size", 0)
        if y <= 0:
            continue
        for name, predicate in CLASSES:
            if predicate(y) and len(bucket[name]) < CASCADES_PER_CLASS:
                bucket[name].append(sample)
                break
        if all(len(bucket[name]) >= CASCADES_PER_CLASS for name, _ in CLASSES):
            break
    return bucket


def evaluate(trainer: TRACETrainer, samples: list) -> list:
    model = trainer.model
    model.eval()
    results = []
    for sample in samples:
        prepared = prepare_sample(sample)
        with torch.no_grad():
            input_data, _ = trainer.create_input_data(prepared, augment=False)
            output = model.forward_batch([input_data])
            pred_log = float(output[0].item())
        y_true = float(sample["activated_size"])
        y_true_log = math.log2(1.0 + y_true)
        L = (y_true_log - pred_log) ** 2  # MSLE для одного каскада
        y_pred = max(2.0 ** pred_log - 1.0, 0.0)
        results.append((y_true, y_pred, L, expert_score(L)))
    return results


def main() -> None:
    print("=== Функциональное тестирование модели ВКаГНС ===\n")


    print(f"Загрузка датасета: {DATASET.name}")
    with open(DATASET, "r", encoding="utf-8") as fin:
        dataset = json.load(fin)
    print(f"  всего каскадов в датасете: {len(dataset)}")


    bucket = collect_samples(dataset)
    for name, _ in CLASSES:
        print(f"  {name:8}: отобрано {len(bucket[name])} каскадов")
    print()


    print(f"Загрузка чекпоинта: {CHECKPOINT.name}")
    args = build_args()
    trainer = TRACETrainer(args)
    print(f"  модель загружена, режим inference")
    print()


    all_results = {}
    for name, _ in CLASSES:
        all_results[name] = evaluate(trainer, bucket[name])


    print("=" * 76)
    print(f"{'Класс':10} | {'N':3} | {'Прошло':6} | {'Доля P':>8} | {'Сред. MSLE':>10} | {'Эксп.':>5}")
    print("-" * 76)

    total_n = total_passed = 0
    total_L = []
    total_S = []
    for name, res in all_results.items():
        n = len(res)
        passed = sum(1 for r in res if r[2] < EPSILON)
        mean_L = sum(r[2] for r in res) / n if n else 0.0
        mean_S = sum(r[3] for r in res) / n if n else 0.0
        P = passed / n * 100 if n else 0.0
        print(f"{name:10} | {n:3} | {passed:6} | {P:>7.1f}% | {mean_L:>10.3f} | {mean_S:>5.2f}")
        total_n += n
        total_passed += passed
        total_L.extend([r[2] for r in res])
        total_S.extend([r[3] for r in res])

    print("-" * 76)
    P_total = total_passed / total_n * 100 if total_n else 0.0
    L_total = sum(total_L) / len(total_L) if total_L else 0.0
    S_total = sum(total_S) / len(total_S) if total_S else 0.0
    print(f"{'ИТОГО':10} | {total_n:3} | {total_passed:6} | {P_total:>7.1f}% | {L_total:>10.3f} | {S_total:>5.2f}")
    print("=" * 76)


    print("\n=== Детализация по каскадам ===")
    for name, res in all_results.items():
        print(f"\n[{name}]")
        print(f"  {'y_true':>8} {'y_pred':>9}  {'MSLE':>7}  балл  качество")
        for y_true, y_pred, L, score in res:
            print(f"  {y_true:>8.0f} {y_pred:>9.1f}  {L:>7.3f}  {score:>3}    {quality_label(L)}")

    print(f"\nПорог теста: ε = {EPSILON} (каскад прошёл, если MSLE < ε)")


if __name__ == "__main__":
    main()
