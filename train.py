#!/usr/bin/env python3
"""
Main training and evaluation script for PRADB (AAAI 2027).

Examples:
  # Single benchmark
  python train.py --datasets ILINet --seeds 1 --device 0

  # Full 8-dataset x 5-seed benchmark
  python train.py --datasets all --seeds 1 2 3 4 5 --eval_samples 20 --device 0 --out runs/results.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lib.metrics import evaluate_split
from pradb import ALL_DATASETS, PRADBConfig
from pradb.trainer import train_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate PRADB (AAAI 2027).")
    parser.add_argument("--datasets", nargs="+", default=["ILINet"], help="Dataset names or 'all'")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--device", type=str, default="cpu", help="'cpu', 'mps', or CUDA GPU id (e.g. '0')")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_samples", type=int, default=20, help="Ensemble size for empirical CRPS (>=2)")
    parser.add_argument("--out", type=str, default="", help="Optional JSON path to save results")
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = ALL_DATASETS if (len(args.datasets) == 1 and args.datasets[0].lower() == "all") else args.datasets
    for d in datasets:
        if d not in ALL_DATASETS:
            raise ValueError(f"Unknown dataset '{d}'. Choose from {ALL_DATASETS} or 'all'.")

    results = []
    for ds in datasets:
        for seed in args.seeds:
            t0 = time.time()
            cfg = PRADBConfig(
                dataset=ds,
                data_root=args.data_root,
                seed=seed,
                device=args.device,
                batch_size=args.batch_size,
            )
            model, data_obj, best_epoch, best_val = train_model(
                cfg,
                epochs=args.epochs,
                patience=args.patience,
                quiet_loader=True,
            )
            test_loader = data_obj["test_dataloader"]
            test_res = evaluate_split(
                model,
                test_loader,
                sample_times=args.eval_samples,
                compute_crps=(args.eval_samples >= 2),
                seed=seed + 200,
            )
            entry = {
                "dataset": ds,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val": round(best_val, 6),
                "mse": test_res["mse"],
                "mae": test_res["mae"],
                "crps": test_res.get("crps"),
                "elapsed_s": round(time.time() - t0, 2),
            }
            results.append(entry)
            crps_s = f" CRPS={entry['crps']:.4f}" if entry["crps"] is not None else ""
            print(
                f"[{ds:12s} | s={seed}] ep={best_epoch:2d} | MSE={entry['mse']:.4f} MAE={entry['mae']:.4f}{crps_s}"
                f" | {entry['elapsed_s']:.1f}s",
                flush=True,
            )

    if len(results) > 1:
        am = float(np.mean([r["mse"] for r in results]))
        aa = float(np.mean([r["mae"] for r in results]))
        cs = [r["crps"] for r in results if r["crps"] is not None]
        ac_s = f" CRPS={float(np.mean(cs)):.4f}" if cs else ""
        print(f"=== MACRO AVG ({len(results)} runs): MSE={am:.4f} MAE={aa:.4f}{ac_s} ===", flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
